#!/usr/bin/env python3
"""
Enhanced Human Pose Estimation for Images
Based on OpenPose with infant movement assessment capabilities
Integrates features from the Infant_movement_assessment research project
"""

import argparse
import cv2
import math
import time
import numpy as np
import os
import pickle
from scipy.ndimage import gaussian_filter
from core.config.config_reader import config_reader
from model import get_testing_model

# OpenPose body part connections
limbSeq = [[2, 3], [2, 6], [3, 4], [4, 5], [6, 7], [7, 8], [2, 9], [9, 10], 
           [10, 11], [2, 12], [12, 13], [13, 14], [2, 1], [1, 15], [15, 17], 
           [1, 16], [16, 18], [3, 17], [6, 18]]

# Part Affinity Field (PAF) mappings
mapIdx = [[31, 32], [39, 40], [33, 34], [35, 36], [41, 42], [43, 44], [19, 20], [21, 22], 
          [23, 24], [25, 26], [27, 28], [29, 30], [47, 48], [49, 50], [53, 54], [51, 52], 
          [55, 56], [37, 38], [45, 46]]

# Colors for visualization (one for each body part connection)
colors = [[255, 0, 0], [255, 85, 0], [255, 170, 0], [255, 255, 0], [170, 255, 0], [85, 255, 0],
          [0, 255, 0], [0, 255, 85], [0, 255, 170], [0, 255, 255], [0, 170, 255], [0, 85, 255], 
          [0, 0, 255], [85, 0, 255], [170, 0, 255], [255, 0, 255], [255, 0, 170], [255, 0, 85]]

def padRightDownCorner(img, stride, padValue):
    """Pad image to make dimensions divisible by stride"""
    h = img.shape[0]
    w = img.shape[1]

    pad = 4 * [None]
    pad[0] = 0  # up
    pad[1] = 0  # left
    pad[2] = 0 if (h % stride == 0) else stride - (h % stride)  # down
    pad[3] = 0 if (w % stride == 0) else stride - (w % stride)  # right
    
    img_padded = img
    pad_up = np.tile(img_padded[0:1, :, :] * 0 + padValue, (pad[0], 1, 1))
    img_padded = np.concatenate((pad_up, img_padded), axis=0)
    pad_left = np.tile(img_padded[:, 0:1, :] * 0 + padValue, (1, pad[1], 1))
    img_padded = np.concatenate((pad_left, img_padded), axis=1)
    pad_down = np.tile(img_padded[-2:-1, :, :] * 0 + padValue, (pad[2], 1, 1))
    img_padded = np.concatenate((img_padded, pad_down), axis=0)
    pad_right = np.tile(img_padded[:, -2:-1, :] * 0 + padValue, (1, pad[3], 1))
    img_padded = np.concatenate((img_padded, pad_right), axis=1)

    return img_padded, pad

def process(input_image, params, model_params, model):
    """
    Enhanced pose processing function based on infant movement assessment system
    Returns comprehensive pose data including visualization
    """
    
    print(f"Processing image: {input_image}")
    
    # Read and validate image
    oriImg = cv2.imread(input_image)
    if oriImg is None:
        raise ValueError(f"Could not read image: {input_image}")
    
    print(f"Image shape: {oriImg.shape}")
    
    # Calculate scale multipliers for multi-scale processing
    multiplier = [x * model_params['boxsize'] / oriImg.shape[0] for x in params['scale_search']]
    print(f"Scale multipliers: {multiplier}")
    
    # Initialize output arrays
    heatmap_avg = np.zeros((oriImg.shape[0], oriImg.shape[1], 19))
    paf_avg = np.zeros((oriImg.shape[0], oriImg.shape[1], 38))

    # Multi-scale processing
    for m, scale in enumerate(multiplier):
        print(f"Processing scale {m+1}/{len(multiplier)}: {scale:.3f}")
        
        # Resize image
        imageToTest = cv2.resize(oriImg, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        imageToTest_padded, pad = padRightDownCorner(imageToTest, model_params['stride'], model_params['padValue'])

        # Prepare input tensor (batch_size=1, height, width, channels)
        input_img = np.transpose(np.float32(imageToTest_padded[:, :, :, np.newaxis]), (3, 0, 1, 2))
        
        try:
            # Model prediction - handle encoding issues
            output_blobs = model.predict(input_img, verbose=0)
        except UnicodeEncodeError as e:
            print(f"Unicode error during prediction: {e}")
            # Try with simpler approach
            try:
                import tensorflow as tf
                # Set environment to avoid unicode issues
                os.environ['PYTHONIOENCODING'] = 'utf-8'
                output_blobs = model.predict(input_img, verbose=0)
            except Exception as e2:
                print(f"Failed to run prediction: {e2}")
                raise

        # Process outputs
        # output[0] = PAFs (Part Affinity Fields), output[1] = heatmaps
        paf = np.squeeze(output_blobs[0])
        heatmap = np.squeeze(output_blobs[1])

        # Resize back to original scale
        paf = cv2.resize(paf, (0, 0), fx=model_params['stride'], fy=model_params['stride'], interpolation=cv2.INTER_CUBIC)
        paf = paf[:imageToTest_padded.shape[0] - pad[2], :imageToTest_padded.shape[1] - pad[3], :]
        paf = cv2.resize(paf, (oriImg.shape[1], oriImg.shape[0]), interpolation=cv2.INTER_CUBIC)

        heatmap = cv2.resize(heatmap, (0, 0), fx=model_params['stride'], fy=model_params['stride'], interpolation=cv2.INTER_CUBIC)
        heatmap = heatmap[:imageToTest_padded.shape[0] - pad[2], :imageToTest_padded.shape[1] - pad[3], :]
        heatmap = cv2.resize(heatmap, (oriImg.shape[1], oriImg.shape[0]), interpolation=cv2.INTER_CUBIC)

        # Accumulate results
        heatmap_avg += heatmap / len(multiplier)
        paf_avg += paf / len(multiplier)

    print("Completed multi-scale processing")

    # Find peaks in heatmaps (joint candidates)
    all_peaks = []
    peak_counter = 0

    print("Finding joint candidates...")
    for part in range(18):  # 18 body parts
        map_ori = heatmap_avg[:, :, part]
        
        # Debug: check heatmap statistics
        if part < 5:  # Only print for first few parts to avoid spam
            print(f"  Part {part}: heatmap range [{map_ori.min():.3f}, {map_ori.max():.3f}], mean: {map_ori.mean():.3f}")
        
        # Apply Gaussian filter
        map_smooth = gaussian_filter(map_ori, sigma=3)

        # Find local maxima
        map_left = np.zeros(map_smooth.shape)
        map_left[1:, :] = map_smooth[:-1, :]
        map_right = np.zeros(map_smooth.shape)
        map_right[:-1, :] = map_smooth[1:, :]
        map_up = np.zeros(map_smooth.shape)
        map_up[:, 1:] = map_smooth[:, :-1]
        map_down = np.zeros(map_smooth.shape)
        map_down[:, :-1] = map_smooth[:, 1:]

        # Use more sensitive thresholds for better detection
        detection_threshold = min(params['thre1'], 0.05)  # Use even lower threshold
        peaks_binary = np.logical_and.reduce((
            map_smooth >= map_left, map_smooth >= map_right, 
            map_smooth >= map_up, map_smooth >= map_down, 
            map_smooth > detection_threshold
        ))
        
        peaks = list(zip(np.nonzero(peaks_binary)[1], np.nonzero(peaks_binary)[0]))  # (x, y)
        peaks_with_score = [x + (map_ori[x[1], x[0]],) for x in peaks]
        peak_ids = range(peak_counter, peak_counter + len(peaks))
        peaks_with_score_and_id = [peaks_with_score[i] + (peak_ids[i],) for i in range(len(peaks))]

        all_peaks.append(peaks_with_score_and_id)
        peak_counter += len(peaks)
    
    total_peaks = sum(len(peaks) for peaks in all_peaks)
    print(f"Found {total_peaks} joint candidates across {len(all_peaks)} body parts")

    # Find connections between body parts using PAFs
    print("Finding limb connections...")
    connection_all = []
    special_k = []
    mid_num = 10

    for k in range(len(mapIdx)):
        score_mid = paf_avg[:, :, [x - 19 for x in mapIdx[k]]]
        candA = all_peaks[limbSeq[k][0] - 1]
        candB = all_peaks[limbSeq[k][1] - 1]
        nA = len(candA)
        nB = len(candB)
        indexA, indexB = limbSeq[k]
        
        if nA != 0 and nB != 0:
            connection_candidate = []
            for i in range(nA):
                for j in range(nB):
                    vec = np.subtract(candB[j][:2], candA[i][:2])
                    norm = math.sqrt(vec[0] * vec[0] + vec[1] * vec[1])
                    if norm == 0:
                        continue
                    vec = np.divide(vec, norm)

                    startend = list(zip(np.linspace(candA[i][0], candB[j][0], num=mid_num),
                                       np.linspace(candA[i][1], candB[j][1], num=mid_num)))

                    vec_x = np.array([score_mid[int(round(startend[I][1])), int(round(startend[I][0])), 0] 
                                     for I in range(len(startend))])
                    vec_y = np.array([score_mid[int(round(startend[I][1])), int(round(startend[I][0])), 1] 
                                     for I in range(len(startend))])

                    score_midpts = np.multiply(vec_x, vec[0]) + np.multiply(vec_y, vec[1])
                    score_with_dist_prior = sum(score_midpts) / len(score_midpts) + min(
                        0.5 * oriImg.shape[0] / norm - 1, 0)
                    # More lenient connection criteria
                    connection_threshold = min(params['thre2'], 0.01)  # Even lower threshold
                    criterion1 = len(np.nonzero(score_midpts > connection_threshold)[0]) > 0.6 * len(score_midpts)  # Reduced from 0.8
                    criterion2 = score_with_dist_prior > -0.5  # Allow slightly negative scores
                    
                    if criterion1 and criterion2:
                        connection_candidate.append([i, j, score_with_dist_prior,
                                                   score_with_dist_prior + candA[i][2] + candB[j][2]])

            connection_candidate = sorted(connection_candidate, key=lambda x: x[2], reverse=True)
            connection = np.zeros((0, 5))
            for c in range(len(connection_candidate)):
                i, j, s = connection_candidate[c][0:3]
                if i not in connection[:, 3] and j not in connection[:, 4]:
                    connection = np.vstack([connection, [candA[i][3], candB[j][3], s, i, j]])
                    if len(connection) >= min(nA, nB):
                        break
            connection_all.append(connection)
        else:
            special_k.append(k)
            connection_all.append([])

    print(f"Found connections for {len(connection_all) - len(special_k)} limb types")

    # Assemble poses from connections
    print("Assembling complete poses...")
    subset = -1 * np.ones((0, 20))
    candidate = np.array([item for sublist in all_peaks for item in sublist])

    for k in range(len(mapIdx)):
        if k not in special_k:
            partAs = connection_all[k][:, 0]
            partBs = connection_all[k][:, 1]
            indexA, indexB = np.array(limbSeq[k]) - 1

            for i in range(len(connection_all[k])):
                found = 0
                subset_idx = [-1, -1]
                for j in range(len(subset)):
                    if subset[j][indexA] == partAs[i] or subset[j][indexB] == partBs[i]:
                        subset_idx[found] = j
                        found += 1

                if found == 1:
                    j = subset_idx[0]
                    if subset[j][indexB] != partBs[i]:
                        subset[j][indexB] = partBs[i]
                        subset[j][-1] += 1
                        subset[j][-2] += candidate[partBs[i].astype(int), 2] + connection_all[k][i][2]
                elif found == 2:  # merge poses
                    j1, j2 = subset_idx
                    membership = ((subset[j1] >= 0).astype(int) + (subset[j2] >= 0).astype(int))[:-2]
                    if len(np.nonzero(membership == 2)[0]) == 0:  # merge
                        subset[j1][:-2] += (subset[j2][:-2] + 1)
                        subset[j1][-2:] += subset[j2][-2:]
                        subset[j1][-2] += connection_all[k][i][2]
                        subset = np.delete(subset, j2, 0)
                    else:  # as like found == 1
                        subset[j1][indexB] = partBs[i]
                        subset[j1][-1] += 1
                        subset[j1][-2] += candidate[partBs[i].astype(int), 2] + connection_all[k][i][2]
                elif not found and k < 17:  # create new pose
                    row = -1 * np.ones(20)
                    row[indexA] = partAs[i]
                    row[indexB] = partBs[i]
                    row[-1] = 2
                    row[-2] = sum(candidate[connection_all[k][i, :2].astype(int), 2]) + connection_all[k][i][2]
                    subset = np.vstack([subset, row])

    print(f"Assembled {len(subset)} pose candidates before filtering")

    # Filter poses - use more lenient thresholds for better detection
    deleteIdx = []
    for i in range(len(subset)):
        # Relaxed filtering: require at least 2 parts with confidence > 0.2
        if subset[i][-1] < 2 or subset[i][-2] / subset[i][-1] < 0.2:
            deleteIdx.append(i)
    subset = np.delete(subset, deleteIdx, axis=0)

    print(f"Final result: {len(subset)} valid poses detected")
    if len(subset) > 0:
        for i, pose in enumerate(subset):
            parts_count = pose[-1]
            avg_score = pose[-2] / pose[-1] if pose[-1] > 0 else 0
            print(f"  Pose {i+1}: {int(parts_count)} parts, avg confidence: {avg_score:.3f}")

    # Create visualization
    print("Creating visualization...")
    canvas = oriImg.copy()
    
    # Draw joint points
    for i in range(18):
        for j in range(len(all_peaks[i])):
            cv2.circle(canvas, tuple(all_peaks[i][j][0:2]), 4, colors[i], thickness=-1)

    # Draw limb connections
    stickwidth = 4
    limbs_drawn = 0

    for i in range(17):  # 17 limb types
        for n in range(len(subset)):  # for each detected pose
            index = subset[n][np.array(limbSeq[i]) - 1]
            if -1 in index:
                continue
                
            # Create limb visualization
            cur_canvas = canvas.copy()
            Y = candidate[index.astype(int), 0]
            X = candidate[index.astype(int), 1]
            mX = np.mean(X)
            mY = np.mean(Y)
            length = ((X[0] - X[1]) ** 2 + (Y[0] - Y[1]) ** 2) ** 0.5
            angle = math.degrees(math.atan2(X[0] - X[1], Y[0] - Y[1]))
            
            # Create polygon for limb
            polygon = cv2.ellipse2Poly((int(mY), int(mX)), (int(length / 2), stickwidth), 
                                     int(angle), 0, 360, 1)
            cv2.fillConvexPoly(cur_canvas, polygon, colors[i])
            canvas = cv2.addWeighted(canvas, 0.4, cur_canvas, 0.6, 0)
            limbs_drawn += 1

    print(f"Drew {limbs_drawn} limb connections")

    # Return comprehensive results
    return {
        'canvas': canvas,
        'peaks': all_peaks,
        'limbs_subset': subset.tolist(),
        'limbs_candidate': candidate.tolist(),
        'total_poses': len(subset),
        'total_peaks': total_peaks,
        'limbs_drawn': limbs_drawn
    }

def save_pose_data(output_dict, output_path, image_name):
    """Save pose data in .pkl format for further analysis"""
    data_path = output_path.replace('.png', '.pkl').replace('.jpg', '.pkl')
    
    # Prepare data for saving (make JSON serializable)
    save_data = {
        'image_name': image_name,
        'peaks': output_dict['peaks'],
        'limbs_subset': output_dict['limbs_subset'],
        'limbs_candidate': output_dict['limbs_candidate'],
        'total_poses': output_dict['total_poses'],
        'total_peaks': output_dict['total_peaks'],
        'limbs_drawn': output_dict['limbs_drawn']
    }
    
    with open(data_path, 'wb') as f:
        pickle.dump(save_data, f)
    
    print(f"Saved pose data to: {data_path}")
    return data_path

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Enhanced Human Pose Estimation for Images')
    parser.add_argument('--image', type=str, required=True, help='Input image path')
    parser.add_argument('--output', type=str, default='output_files/result.png', help='Output image path')
    parser.add_argument('--model', type=str, default='core/models/keras/model.h5', help='Model weights file')
    parser.add_argument('--save_data', action='store_true', help='Save pose data as .pkl file')

    args = parser.parse_args()
    
    # Set encoding to avoid Unicode issues
    os.environ['PYTHONIOENCODING'] = 'utf-8'
    os.environ['LANG'] = 'en_US.UTF-8'
    
    print("="*60)
    print("Enhanced Human Pose Estimation")
    print("="*60)
    
    tic = time.time()
    print('Starting processing...')

    try:
        # Load model
        print('Loading model architecture...')
        model = get_testing_model(np_branch1=38, np_branch2=19)
        
        print(f'Loading weights from: {args.model}')
        model.load_weights(args.model)

        # Load configuration
        print('Loading configuration...')
        params, model_params = config_reader()

        # Process image
        print('Processing pose estimation...')
        output_dict = process(args.image, params, model_params, model)

        # Create output directory
        os.makedirs(os.path.dirname(args.output), exist_ok=True)

        # Save visualization
        cv2.imwrite(args.output, output_dict['canvas'])
        print(f'Visualization saved to: {args.output}')

        # Save pose data if requested
        if args.save_data:
            save_pose_data(output_dict, args.output, args.image)

        # Processing time
        toc = time.time()
        print(f'Processing completed in {toc - tic:.3f} seconds')
        
        # Summary
        print("\nResults Summary:")
        print(f"  • Total poses detected: {output_dict['total_poses']}")
        print(f"  • Total joint candidates: {output_dict['total_peaks']}")
        print(f"  • Limb connections drawn: {output_dict['limbs_drawn']}")
        print(f"  • Output saved to: {args.output}")
        
        if output_dict['total_poses'] == 0:
            print("\nNOTE: No poses detected. Try adjusting detection thresholds in config file.")
        else:
            print(f"\n✓ Successfully detected and visualized {output_dict['total_poses']} pose(s)")

    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()
        
    print("="*60)
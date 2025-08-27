#!/usr/bin/env python3
"""
Complete script to extract poses from video and create visualization
"""
import cv2
import numpy as np
import pickle
import os
from scipy.ndimage import gaussian_filter

# Add numpy compatibility fixes
np.float = float
np.int = int
np.complex = complex
np.bool = bool
np.object = object
np.unicode = str
np.str = str

from model import get_testing_model
from config_reader_colab import config_reader_colab
import skvideo.io

def extract_pose_from_frame(frame, model, params, model_params):
    """Extract pose from a single frame"""
    oriImg = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    multiplier = [x * model_params['boxsize'] / oriImg.shape[0] for x in params['scale_search']]
    heatmap_avg = np.zeros((oriImg.shape[0], oriImg.shape[1], 19))
    paf_avg = np.zeros((oriImg.shape[0], oriImg.shape[1], 38))

    # Multi-scale processing
    for m in range(len(multiplier)):
        scale = multiplier[m]
        imageToTest = cv2.resize(oriImg, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        
        # Padding
        h, w = imageToTest.shape[:2]
        stride = model_params['stride']
        pad_h = (stride - h % stride) % stride
        pad_w = (stride - w % stride) % stride
        imageToTest_padded = np.pad(imageToTest, ((0, pad_h), (0, pad_w), (0, 0)), 
                                   mode='constant', constant_values=model_params['padValue'])
        
        input_img = np.transpose(np.float32(imageToTest_padded[:,:,:,np.newaxis]), (3,0,1,2))
        
        # Model prediction
        output_blobs = model.predict(input_img, verbose=0)
        
        # Process heatmap
        heatmap = np.squeeze(output_blobs[1])
        heatmap = cv2.resize(heatmap, (0, 0), fx=stride, fy=stride, interpolation=cv2.INTER_CUBIC)
        heatmap = heatmap[:h, :w, :]
        heatmap = cv2.resize(heatmap, (oriImg.shape[1], oriImg.shape[0]), interpolation=cv2.INTER_CUBIC)
        
        # Process PAF
        paf = np.squeeze(output_blobs[0])
        paf = cv2.resize(paf, (0, 0), fx=stride, fy=stride, interpolation=cv2.INTER_CUBIC)
        paf = paf[:h, :w, :]
        paf = cv2.resize(paf, (oriImg.shape[1], oriImg.shape[0]), interpolation=cv2.INTER_CUBIC)
        
        heatmap_avg += heatmap / len(multiplier)
        paf_avg += paf / len(multiplier)
    
    # Find peaks
    all_peaks = []
    peak_counter = 0
    
    for part in range(18):
        map_ori = heatmap_avg[:, :, part]
        map_filtered = gaussian_filter(map_ori, sigma=3)
        
        # Peak detection
        map_left = np.zeros(map_filtered.shape)
        map_left[1:, :] = map_filtered[:-1, :]
        map_right = np.zeros(map_filtered.shape)
        map_right[:-1, :] = map_filtered[1:, :]
        map_up = np.zeros(map_filtered.shape)
        map_up[:, 1:] = map_filtered[:, :-1]
        map_down = np.zeros(map_filtered.shape)
        map_down[:, :-1] = map_filtered[:, 1:]
        
        peaks_binary = np.logical_and.reduce((
            map_filtered >= map_left, map_filtered >= map_right, 
            map_filtered >= map_up, map_filtered >= map_down, 
            map_filtered > params['thre1']
        ))
        
        peaks = list(zip(np.nonzero(peaks_binary)[1], np.nonzero(peaks_binary)[0]))
        peaks_with_score = [x + (map_ori[x[1], x[0]],) for x in peaks]
        id_range = range(peak_counter, peak_counter + len(peaks))
        peaks_with_score_and_id = [peaks_with_score[i] + (id_range[i],) for i in range(len(id_range))]
        
        all_peaks.append(peaks_with_score_and_id)
        peak_counter += len(peaks)
    
    return all_peaks, heatmap_avg, paf_avg

def create_pose_overlay(input_image, all_peaks):
    """Create pose overlay visualization"""
    canvas = input_image.copy()
    
    # Body part colors (18 parts)
    colors = [
        [255, 0, 0], [255, 85, 0], [255, 170, 0], [255, 255, 0], [170, 255, 0], [85, 255, 0],
        [0, 255, 0], [0, 255, 85], [0, 255, 170], [0, 255, 255], [0, 170, 255], [0, 85, 255], 
        [0, 0, 255], [85, 0, 255], [170, 0, 255], [255, 0, 255], [255, 0, 170], [255, 0, 85]
    ]
    
    # Draw keypoints
    for i in range(18):
        for j in range(len(all_peaks[i])):
            x, y = int(all_peaks[i][j][0]), int(all_peaks[i][j][1])
            cv2.circle(canvas, (x, y), 4, colors[i], thickness=-1)
    
    return canvas

def main():
    print("=== Pose Extraction and Visualization ===")
    
    try:
        # Load model and config
        print("Loading model...")
        model = get_testing_model(np_branch1=38, np_branch2=19, stages=6)
        model.load_weights('./model/keras/model.h5')
        
        print("Loading configuration...")
        params, model_params = config_reader_colab()
        
        # Read first frame
        print("Reading video frame...")
        reader = skvideo.io.FFmpegReader('./sample_videos/example_infant.mov')
        frame = next(iter(reader.nextFrame()))
        reader.close()
        
        print(f"Frame shape: {frame.shape}")
        
        # Extract poses
        print("Extracting poses...")
        all_peaks, heatmap_avg, paf_avg = extract_pose_from_frame(frame, model, params, model_params)
        
        # Create visualization
        print("Creating pose overlay...")
        pose_overlay = create_pose_overlay(frame, all_peaks)
        
        # Save results
        output_image = './sample_videos/pose_visualization.jpg'
        cv2.imwrite(output_image, pose_overlay)
        
        # Save pose data
        pose_data = {
            'all_peaks': all_peaks,
            'frame_shape': frame.shape,
            'num_parts_detected': sum(len(peaks) for peaks in all_peaks),
            'individual_detections': [len(peaks) for peaks in all_peaks]
        }
        
        output_data = './sample_videos/pose_data_complete.pkl'
        with open(output_data, 'wb') as f:
            pickle.dump(pose_data, f)
        
        # Print summary
        print("\\n=== RESULTS ===")
        print(f"✓ Pose overlay saved: {output_image}")
        print(f"✓ Pose data saved: {output_data}")
        print(f"✓ Total keypoints detected: {pose_data['num_parts_detected']}")
        print("\\nDetections per body part:")
        
        part_names = ['nose', 'neck', 'R_shoulder', 'R_elbow', 'R_wrist', 'L_shoulder', 
                     'L_elbow', 'L_wrist', 'R_hip', 'R_knee', 'R_ankle', 'L_hip', 
                     'L_knee', 'L_ankle', 'R_eye', 'L_eye', 'R_ear', 'L_ear']
        
        for i, (name, count) in enumerate(zip(part_names, pose_data['individual_detections'])):
            if count > 0:
                print(f"  {name}: {count}")
        
        print("\\n=== HOW TO READ THE RESULTS ===")
        print("# Load pose data:")
        print("import pickle")
        print(f"data = pickle.load(open('{output_data}', 'rb'))")
        print("peaks = data['all_peaks']")
        print("# Each peak: [x, y, confidence_score, id]")
        print("# peaks[body_part_index][detection_index] gives you the keypoint")
        
        return True
        
    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = main()
    if success:
        print("\\n🎉 SUCCESS: Pose extraction completed!")
    else:
        print("\\n💥 FAILED: Check error messages above.")
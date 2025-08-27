# Human Pose Analyzer

Enhanced OpenPose implementation for pose estimation with multi-scale processing and infant movement analysis capabilities.

## Prerequisites

- Python 3.8 or higher
- Windows/Linux/macOS
- 8GB+ RAM recommended
- GPU with CUDA support (optional but recommended)

## Installation

1. **Navigate to the project directory:**
   ```bash
   cd human-pose-analyzer
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Verify installation:**
   ```bash
   # Check that model files exist
   ls core/models/keras/
   # Should show: model.h5, original_cmu_model.h5, trained_model.h5
   ```

## Usage

⚠️ **IMPORTANT**: Demo scripts require explicit permission before execution due to computational requirements.

### Image Processing

```bash
# Basic image processing (requires permission)
python demo_image.py --image "sample_data/images/infant.jpg" --output "output_files/result.png"

# Using infant-trained model (best for infant poses)
python demo_image.py --image "sample_data/images/infant.jpg" --output "output_files/infant_result.png" --model "core/models/keras/trained_model.h5"

# Save pose data for analysis
python demo_image.py --image "sample_data/images/infant.jpg" --save_data
```

### Video Processing

```bash
# Process video (requires permission - computationally intensive)
python demo_video.py --video "sample_data/videos/example_infant.mov" --output "output_files/video_result.mp4"
```

## Available Models

1. **trained_model.h5** - Infant-trained model (recommended for infant poses)
2. **model.h5** - Default OpenPose model (general human pose estimation)  
3. **original_cmu_model.h5** - Original CMU implementation

## Expected Results

Based on successful test runs:
- **Poses detected**: 3 poses
- **Joint candidates**: 25 keypoints
- **Limb connections**: 19 connections drawn
- **Processing time**: ~28 seconds
- **Output**: PNG visualization + optional .pkl pose data

## Command Line Options

### demo_image.py
- `--image`: Input image path (required)
- `--output`: Output image path (default: output_files/result.png)
- `--model`: Model file (default: core/models/keras/model.h5)
- `--save_data`: Save pose data as .pkl file

### demo_video.py  
- `--video`: Input video path (required)
- `--output`: Output video path (default: output_files/video_result.mp4)
- `--model`: Model file (default: core/models/keras/model.h5)

## Project Structure

```
human-pose-analyzer/
├── core/
│   ├── models/keras/           # Model files (.h5)
│   ├── config/                 # Configuration files
│   ├── utils/                  # Utility functions
│   └── processing/             # Processing modules
├── sample_data/
│   ├── images/                 # Test images (infant.jpg)
│   └── videos/                 # Test videos
├── output_files/               # Results directory
├── demo_image.py               # Image processing script
├── demo_video.py               # Video processing script
├── requirements.txt            # Dependencies
└── README.md                   # This file
```

## Troubleshooting

### Common Issues

**Unicode Encoding Error**
- Fixed automatically with UTF-8 encoding

**Model Not Found**
- Verify model files exist in `core/models/keras/`
- Check file paths are correct

**Poor Detection Results**  
- Use `trained_model.h5` for infant images
- Ensure good image quality and lighting
- Check image contains visible human poses

**Memory Errors**
- Close other applications
- Reduce image resolution
- Use CPU if GPU memory insufficient

**Slow Processing**
- Enable CUDA GPU acceleration
- Use smaller input images
- Ensure sufficient system resources

## Output Files

- **Visualization**: PNG images with skeleton overlay
- **Pose Data**: .pkl files with joint coordinates and confidence scores
- **Processing Reports**: Console output with detection statistics

## Technical Notes

- Multi-scale processing with 4 scale factors
- 18 joint keypoints detection
- Part Affinity Fields (PAF) for limb connections
- Enhanced thresholds for better infant pose detection
- Windows-compatible with Unicode fixes

---

**Status**: Production ready  
**Version**: Enhanced OpenPose with infant analysis capabilities  
**Last Updated**: August 2025

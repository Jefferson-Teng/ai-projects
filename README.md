# vision-capture

Python projects for real-time face, hand and body tracking using OpenCV and MediaPipe.

This repo collects small computer-vision experiments. Each script is self-contained
and can be run on its own. More tracking projects will be added over time.

## Projects

| File | Description |
| --- | --- |
| `pose_hand_tracking.py` | Tracks body pose and hand landmarks at the same time. Uses squared Euclidean distance to match each detected hand to the nearest pose wrist, fixing left/right label mismatches between the two MediaPipe models. |

## How to run

pip install -r requirements.txt
python pose_hand_tracking.py

The script opens your webcam. Press ESC to quit.

## Notes

MediaPipe ships its models inside the Python package, so no weight files are stored here.
For projects that need large model files, use Hugging Face instead.

## License

MIT

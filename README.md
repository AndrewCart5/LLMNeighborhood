#                                           YoloV11Trained
The trained weights for a yolov11 model trained to detect environmental indicators

## Training, validation, and testing

`train_validate.py` contains the code to train, validate, and test a YOLO11
object detection model. It trains for 20 epochs, validates during training,
then reports validation and test mAP metrics. These metrics can be used to
assess the accuracy of the model trained on the data. They do not independently
verify that the training data's labels are correct.

Install PyTorch and Ultralytics, and provide a dataset YAML file with `train`,
`val`, and `test` splits, class names, and paths to the labeled dataset.
`TrainedImages` contains a subset of the images used to train the YOLO11 model;
the complete dataset and YAML file are not included in this repository.

```bash
pip install torch ultralytics
python train_validate.py --data /path/to/dataset.yaml
```

By default, training starts from `yolo11n.pt`. To fine-tune the weights in this
repository instead, add `--model best.pt`. CUDA is used when available;
otherwise training runs on the CPU.

## Claude Opus 4.7 evaluation

`Claude4.7OpusPrompt.py` sends images listed in an Excel file to Claude Opus 4.7
and saves its responses to `road_analysis_results.csv`. The responses can be
compared with the labeled data to assess accuracy; the script does not perform
that comparison or calculate an accuracy score.

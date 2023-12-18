I am a big fan of YOLO (You Only Look Once) models, especially version 8. It is easy to train and deploy, even in the medical imaging domain. I recently finished a classification problem using YOLOv8, and it worked quite well. However, the main issue was its lack of an inbuilt Explainable results function like GRAD-CAM or Eigen-CAM. After searching on the internet for hours, I found a GitHub repository that does exactly what I wanted, and even more. It is also easy to use. So, let’s see how to use:

1. Introduction
1. Step cloning github repository
1. Importing libraries
1. Initializing EigenCAM

The integration of [Eigen-CAM](https://arxiv.org/abs/2008.00299) into YOLO (You Only Look Once) object detectors has marked a significant advancement in explainable Artificial Intelligence (XAI) for visual object detection. This integration is particularly notable given the complexity of contemporary computer vision models and the need to explain their behavior more transparently. [Eigen-CAM](https://arxiv.org/abs/2008.00299) (Eigen Class Activation Mapping) is instrumental in making sense of how these models arrive at specific predictions.
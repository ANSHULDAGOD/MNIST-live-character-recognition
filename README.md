# MNIST Live Character Recognition

This is a small handwritten digit recognition project I built using a CNN and Flask.

The idea is simple: draw a digit from 0 to 9 on the screen, and the model tries to figure out what digit you drew.

I mainly made this project to understand how CNNs work with image data and how a trained model can be connected to a web application.

## How it works

The project has two main parts.

First, the CNN is trained on the MNIST handwritten digit dataset. After training, the model is saved and doesn't need to be trained every time the application runs.

Then the Flask application loads the saved model. When a digit is drawn on the canvas, the image is sent to the backend, processed, and passed to the model.

The basic flow is:

Draw digit
→ preprocess image
→ CNN model
→ prediction
→ display result

## What I used

- Python
- TensorFlow / Keras
- OpenCV
- NumPy
- Flask
- HTML
- CSS
- JavaScript

## The Model

I used a Convolutional Neural Network (CNN) for the classification.

The model is trained to recognize the 10 MNIST classes:

```text
0 1 2 3 4 5 6 7 8 9

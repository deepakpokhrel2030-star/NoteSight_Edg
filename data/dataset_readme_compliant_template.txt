Dataset purpose:
Multi-currency banknote denomination recognition for the CW2 EdgeVision project.

Classes:
GBP 5, 10, 20, 50
EUR 5, 10, 20
USD 1, 5, 10

Image source:
Locally captured RGB photographs using a Raspberry Pi Camera and/or smartphone camera.

Collection method:
Each denomination was photographed as front and back views, from varied angles, distances, lighting conditions, and backgrounds. Images were checked manually for blur, incorrect labels, duplicate bursts, faces/personal information in the background, and unusable crops.

Split method:
Images were split into train, validation, test, and pi_holdout folders after collection. Near-duplicate images from the same physical note and capture session were kept in the same split to reduce data leakage. The pi_holdout split was not used for training or model selection.

Dataset limitation:
The images support denomination recognition and visual consistency screening. They do not provide UV, magnetic, tactile, substrate, or counterfeit authentication evidence.

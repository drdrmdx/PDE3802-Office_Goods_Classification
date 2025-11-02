# PDE3802-Office_Goods_Classification

## Description

This project provides a graphical user interface (GUI) for classifying office goods using a pre-trained machine learning model. Users can upload images of office supplies, and the application will predict the category of the item among 9 classes 'book', 'bottle', 'chair', 'keyboard', 'mouse', 'mug', 'pen', 'phone', 'stapler'

Live prediction can be performed using a webcam feed.

## Installation

1. Clone the repository:

```bash
git clone https://github.com/drdrmdx/PDE3802-Office_Goods_Classification.git
```

Or download the ZIP file from GitHub and extract it to your desired location.
 
2. Navigate to the project directory:

```bash
cd PDE3802-Office_Goods_Classification
```

3. Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Ensure you have a webcam connected to your computer and permission to access it. Then,

run the following command to start the classification GUI:

```bash
python classification_ui.py
```

Note:

- To predict an image, click the "Upload Image" button and select an image file from your computer. Then click on "Predict Class" to see the classification result.
- To use the webcam for live prediction, click the "Live Camera" button. The application will access your webcam and display the live feed with predictions.
- In case the webcam does not open, ensure that your system has a functional webcam, and that no other application is using it. You may also need to check your system's privacy settings to allow the application to access the webcam.
- To stop the live camera feed, click the "Stop Camera" button.


## Additional Information

- For the dataset and model training details, please look into the folder `dataset`. There will be a `dataset/README.md` file explaining how to download the dataset.
- Model training has been done on Google Colab using a GPU runtime. Please look into the notebook `notebooks/model_training.ipynb` for more details.
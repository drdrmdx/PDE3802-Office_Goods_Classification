import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
import easygui
import cv2
# TODO: remove this later
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, decode_predictions
from tensorflow.keras.preprocessing import image
import numpy as np


class ImageInterface:
    def __init__(self, root):
        self.root = root
        self.base_color = "#f0f0f0"
        self.fps = 10  # target frames per second for webcam
        # load a model, using MobileNetV2 for basic testing
        self.model = MobileNetV2(weights='imagenet')
        self.current_image = "" # placeholder for displayed image
        self.base_empty_image = "images/blank_canvas.png" # image to be displayed when no image is loaded
        self.current_image_present = False # boolean to check if a real image is loaded
        self.window_settings()
        self.add_buttons()
        self.show_image(self.base_empty_image, False)

    def window_settings(self):
        """function to create dimensions of window and setup frames of images"""
        self.root.title("Image Classification")

        # define custom width+height for tkinter window
        tk_width = 600
        tk_height = 700

        # # get monitor screen dimension
        # screen_width = self.root.winfo_screenwidth()
        # screen_height = self.root.winfo_screenheight()
        # # calculate the center point and offset by tkinter window size
        # offset_x = int(screen_width/2 - tk_width / 2)
        # offset_y = int(screen_height/2 - tk_height / 2)
        # # opening window in center of screen
        # self.root.geometry(f'{tk_width}x{tk_height}+{offset_x}+{offset_y}')

        # use this if dual monitors, it will appear on screen but not center
        self.root.geometry(f'{tk_width}x{tk_height}')
        
        self.root.configure(bg=self.base_color)

        # title label
        tk.Label(
            self.root, text="Image Classification",
            font=("Arial", 15, "bold"), bg=self.base_color,
        ).pack(pady=10)

        # add a frame to display the image uploaded
        self.image_frame = tk.Frame(self.root, bg=self.base_color,
                                    width=tk_width, height=(tk_height-150))
        self.image_frame.pack(pady=(5, 5))
        self.image_frame.pack_propagate(False) # stop frame from resizing

        self.image_label = tk.Label(self.image_frame, bg=self.base_color)
        self.image_label.pack(expand=True)

        # label to show prediction
        self.active_prediction_label = tk.Label(
            self.root, text="",
            font=("Arial", 12), bg=self.base_color,
        )
        self.active_prediction_label.pack(pady=5)


    def add_buttons(self):
        """Add upload, camera and exit buttons"""
        # separate frame to house the buttons to place them in grids
        button_frame = tk.Frame(self.root, bg=self.base_color)
        button_frame.pack(pady=5, padx=5)
        # button for image upload from computer
        style = ttk.Style()
        style.theme_use("clam")  # allows color customization on Windows
        style.configure(
            "Green.TButton",
            background="#46C263", foreground="white",
            font=("Arial", 12), padding=8, borderwidth=0,
        )
        style.map(
            "Green.TButton",
            background=[("active", "#3AAA56"), ("disabled", "#5B9B6B")],
            foreground=[("disabled", "#E0E0E0")],
        )
        style.configure(
            "Red.TButton",
            background="#F32F21", foreground="white",
            font=("Arial", 12), padding=8, borderwidth=0,
        )
        style.map(
            "Red.TButton",
            background=[("active", "#D12218"), ("disabled", "#F9A9A4")],
            foreground=[("disabled", "#E0E0E0")],
        )

        self.upload_button = ttk.Button(
            button_frame, text="Upload Image", command=self.upload_image,
            style="Green.TButton",
        )
        
        self.predict_button = ttk.Button(
            button_frame, text="Predict Class", command=self.predict_image_class,
            style="Green.TButton",
        )
        
        self.live_cam_button = ttk.Button(
            button_frame, text="Live Camera", command=self.live_camera_prediction,
            style="Red.TButton",
        )
        
        exit_button = ttk.Button(
            button_frame, text='Exit', command=lambda: root.quit(),
        )
        
        self.upload_button.grid(row=0, column=0, padx=10, ipadx=10, ipady=5)
        self.predict_button.grid(row=0, column=1, padx=10, ipadx=10, ipady=5)
        self.live_cam_button.grid(row=0, column=2, padx=10, ipadx=10, ipady=5)
        exit_button.grid(row=0, column=3, padx=10, ipadx=10, ipady=5)


    def upload_image(self):
        """Upload an image from computer"""
        file_path = easygui.fileopenbox(
            title="Select an Image",
            filetypes=["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.gif"]
        )
        # if image exists, show it in the UI
        if file_path:
            self.show_image(file_path)


    def show_image(self, image_path, real_image=True):
        """
        method to display uploaded or captured image in Tkinter window
        Args:
            image_path (str): path to the image file
            real_image (bool): whether the image is a real image or placeholder
        """
        try:
            image = Image.open(image_path)
            # resize image TODO
            image.thumbnail((600, 400))
            # need to convert to a format compatible with Tkinter
            photo = ImageTk.PhotoImage(image)
            # update label to display the image
            self.image_label.configure(image=photo)
            self.image_label.image = photo
            # store path for prediction
            self.current_image = image_path
            self.current_image_present = real_image
            # additional info for debugging
            if real_image:
                print(f"Displayed image: {image_path}")
                print(f"Size: {image.width}x{image.height}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to display image:\n{e}")
            print("Error displaying image: ", e)


    def predict_image_class(self):
        """Predict the class of the currently loaded image and update the UI."""
        # Make sure there's an image to predict
        if not self.current_image_present:
            # inform via terminal for logging and popup
            messagebox.showerror("Error", f"Choose an image first")
            print("Choose an image first")
            return

        # update UI
        print("predicting")
        self.active_prediction_label['text'] = "Predicting..."

        try:
            # Load the image and resize to model input size (224x224)
            img = image.load_img(self.current_image, target_size=(224, 224))
            # convert to numpy array
            img_array = image.img_to_array(img)           # shape: (224, 224, 3)
            prediction_label = self.predict_from_image_array(img_array)
            # update UI and return the prediction
            print("Prediction:", prediction_label)
            self.active_prediction_label['text'] = prediction_label
        
        except Exception as e:
            # Show error to the user and print for debugging
            messagebox.showerror("Error", f"Prediction failed:\n{e}")
            print("Error predicting image: ", e)
            

    def live_camera_prediction(self):
        """function to predict class from webcam live"""
        # disable button to prevent multiple clicks
        self.live_cam_button.config(text="Stop Camera", command=self.stop_camera)
        self.upload_button.config(state=tk.DISABLED)
        self.predict_button.config(state=tk.DISABLED)
        try:
            # Initialize webcam (0 is default camera)
            self.camera = cv2.VideoCapture(0)
            # check if camera is available
            if not self.camera.isOpened():
                messagebox.showerror("Camera Error", "Cannot access camera.")
                print("Error: Cannot access camera.")
                return
            
            self.update_camera_frame()
        except Exception as e:
            # display error in popup window and terminal
            messagebox.showerror("Error", f"Failed to capture image:\n{e}")
            print("Error displaying image: ", e)


    def update_camera_frame(self):
        """Update the Tkinter image label with live camera feed."""
        ret, frame = self.camera.read()
        if not ret:
            print("Error reading camera frame.")
            self.stop_camera()
            return

        # TODO: does this matter? predict before updating UI to save time
        img = cv2.resize(frame, (224, 224))                 # shape: (224, 224, 3)
        prediction_label = self.predict_from_image_array(img)
        # Convert to RGB for Tkinter display
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame)
        img.thumbnail((600, 450))
        photo = ImageTk.PhotoImage(image=img)

        # update Tkinter UI
        self.image_label.configure(image=photo)
        self.image_label.image = photo

        # display prediction
        self.active_prediction_label['text'] = prediction_label
        print("Prediction:", prediction_label)

        # update camera depending on fps chosen
        delay = int(1000/self.fps) # calculate the number of ms per detection
        self.root.after(delay, self.update_camera_frame)
    
    
    def stop_camera(self):
        """Stop webcam and release resources."""
        # check if camera has been initialized
        if hasattr(self, 'camera') and self.camera.isOpened():
            self.camera.release()
        
        # remove image from UI
        self.show_image(self.base_empty_image, False)
        self.active_prediction_label['text'] = ""
        print("Camera stopped.")
        # re-enable button
        self.live_cam_button.config(text="Live Camera", command=self.live_camera_prediction)
        self.upload_button.config(state=tk.NORMAL)
        self.predict_button.config(state=tk.NORMAL)

   
    def predict_from_image_array(self, img_array: np.ndarray) -> str:
        """predict the class of an image as a numpy array"""
        x = np.expand_dims(img_array.astype(np.float32), axis=0)  # shape: (1, 224, 224, 3)
        x = preprocess_input(x)               # preprocessing for this model
        # run the model to get predictions
        preds = self.model.predict(x, verbose=0)
        # use only the best prediction, top=1
        decoded = decode_predictions(preds, top=1)[0][0]
        # decoded -> (id, label, probability)
        prediction_label = f"{decoded[1]} ({decoded[2]*100:.2f}%)"
        # update UI and return the prediction
        return prediction_label
        

if __name__ == "__main__":
    root = tk.Tk()
    app = ImageInterface(root)
    root.mainloop()

    print("Goodbye")

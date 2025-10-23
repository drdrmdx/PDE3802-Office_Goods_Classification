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
        self.window_settings()
        self.add_buttons()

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

        self.current_image_prediction_label = tk.Label(
            self.root, text="Predicted class",
            font=("Arial", 12), bg=self.base_color,
        )
        self.current_image_prediction_label.pack(pady=5)


    def add_buttons(self):
        """Add upload, camera and exit buttons"""
        # separate frame to house the buttons to place them in grids
        button_frame = tk.Frame(self.root, bg=self.base_color)
        button_frame.pack(pady=5, padx=5)
        # button for image upload from computer
        upload_btn = tk.Button(
            button_frame, text="Upload Image", command=self.upload_image,
            bg="#46C263", fg="white",
        )

        capture_button = tk.Button(
            button_frame, text="Camera", command=self.camera_capture,
            bg="#2196F3", fg="white",
        )
        
        self.live_cam_button = tk.Button(
            button_frame, text="Live Camera", command=self.live_camera_prediction,
            bg="#F32F21", fg="white",
        )
        
        stop_live_cam_button = tk.Button(
            button_frame, text="Stop Camera", command=self.stop_camera,
            bg="#F32F21", fg="white",
        )

        predict_button = tk.Button(
            button_frame, text="Predict Class", command=self.predict_image_class,
            bg="#000000", fg="white"
        )

        exit_button = ttk.Button(
            button_frame, text='Exit', command=lambda: root.quit(),
        )
        
        upload_btn.grid(row=0, column=0, padx=10, ipadx=10, ipady=5)
        capture_button.grid(row=0, column=1, padx=10, ipadx=10, ipady=5)
        self.live_cam_button.grid(row=0, column=2, padx=10, ipadx=10, ipady=5)
        stop_live_cam_button.grid(row=0, column=3, padx=10, ipadx=10, ipady=5)
        predict_button.grid(row=0, column=4, padx=10, ipadx=10, ipady=5)
        exit_button.grid(row=0, column=5, padx=10, ipadx=10, ipady=5)


    def upload_image(self):
        """Upload an image from computer"""
        file_path = easygui.fileopenbox(
            title="Select an Image",
            filetypes=["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.gif"]
        )
        # if image exists, show it in the UI
        if file_path:
            self.show_image(file_path)


    def show_image(self, image_path):
        """method to display uploaded or captured image in Tkinter window"""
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
            # additional info for debugging
            print(f"Displayed image: {image_path}")
            print(f"Size: {image.width}x{image.height}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to display image:\n{e}")
            print("Error displaying image: ", e)


    def camera_capture(self):
        """function to take a picture from webcam"""
        try:
            # Initialize webcam (0 is default camera)
            camera = cv2.VideoCapture(0)
            # check if camera is available
            if not camera.isOpened():
                messagebox.showerror("Camera Error", "Cannot access camera.")
                print("Error: Cannot access camera.")
                return
            # display msg on new camera window
            messagebox.showinfo("Camera", "Camera - Press Space to Capture | Esc to exit")
            print("Camera - Press Space to Capture | Esc to exit")

            while True:
                ret, frame = camera.read()
                if not ret:
                    break

                cv2.imshow("Camera - Press Space to Capture | Esc to exit", frame)
                key = cv2.waitKey(1)
                if key == 27:  # Esc
                    print("camera capture cancelled")
                    break
                elif key == 32:  # Space
                    image_name = "camera_image.jpg"
                    cv2.imwrite(image_name, frame)
                    print(f"image taken from camera | saved as {image_name}")
                    camera.release()
                    cv2.destroyAllWindows()
                    self.show_image(image_name)
                    return

            camera.release()
            cv2.destroyAllWindows()
        except Exception as e:
            # display error in popup window and terminal
            messagebox.showerror("Error", f"Failed to capture image:\n{e}")
            print("Error displaying image: ", e)


    def predict_image_class(self):
        """Predict the class of the currently loaded image and update the UI."""
        # Make sure there's an image to predict
        if not self.current_image:
            # inform via terminal for logging and popup
            messagebox.showerror("Error", f"Choose an image first")
            print("Choose an image first")
            return

        # update UI
        print("predicting")
        self.current_image_prediction_label['text'] = "Predicting..."

        try:
            # Load the image and resize to model input size (224x224)
            img = image.load_img(self.current_image, target_size=(224, 224))
            # convert to numpy array
            x = image.img_to_array(img)           # shape: (224, 224, 3)
            x = np.expand_dims(x, axis=0)         # shape: (1, 224, 224, 3)
            x = preprocess_input(x)               # preprocessing for this model
            # run the model to get predictions
            preds = self.model.predict(x)
            # use only the best prediction, top=1
            decoded = decode_predictions(preds, top=1)[0][0]
            # decoded -> (id, label, probability)
            prediction_label = f"{decoded[1]} ({decoded[2]*100:.2f}%)"
            # update UI and return the prediction
            print("Prediction:", prediction_label)
            self.current_image_prediction_label['text'] = prediction_label
            return prediction_label
        
        except Exception as e:
            # Show a helpful error to the user and print for debugging
            messagebox.showerror("Error", f"Prediction failed:\n{e}")
            print("Error predicting image: ", e)
            

    def live_camera_prediction(self):
        """function to predict class from webcam live"""
        # disable button to prevent multiple clicks
        self.live_cam_button.config(text="Camera Running", state=tk.DISABLED, bg="#F32F21", fg="white",)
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

        # predict before updating UI to save time
        prediction_label = self.predict_frame(frame)
        # Convert to RGB for Tkinter display
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame)
        img.thumbnail((600, 450))
        photo = ImageTk.PhotoImage(image=img)

        # update Tkinter UI
        self.image_label.configure(image=photo)
        self.image_label.image = photo

        # display prediction
        self.current_image_prediction_label['text'] = prediction_label
        print("Prediction:", prediction_label)

        # update camera depending on fps chosen
        delay = int(1000/self.fps) # calculate the number of ms per detection
        self.root.after(delay, self.update_camera_frame)
    
    
    def stop_camera(self):
        """Stop webcam and release resources."""
        # check is camera has been initialized
        if hasattr(self, 'camera') and self.camera.isOpened():
            self.camera.release()
        
        # remove image from UI
        self.image_label.configure(image=None)
        self.image_label.image = None
        self.current_image_prediction_label['text'] = ""
        print("Camera stopped.")
        # re-enable button
        self.live_cam_button.config(text="Live Camera", state=tk.ACTIVE, bg="#F32F21", fg="white",)

    def predict_frame(self, frame: np.ndarray) -> str:
        # Resize + preprocess frame for model
        img = cv2.resize(frame, (224, 224))                 # shape: (224, 224, 3)
        x = np.expand_dims(img.astype(np.float32), axis=0)  # shape: (1, 224, 224, 3)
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

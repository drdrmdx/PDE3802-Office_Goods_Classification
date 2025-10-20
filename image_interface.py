import tkinter as tk
from tkinter import ttk, messagebox
# TODO: REMOVE THIS ALTER
# from tkinter import filedialog
from PIL import Image, ImageTk
import easygui
import cv2


class ImageInterface:
    def __init__(self, root):
        self.root = root
        self.base_color = "#f0f0f0"
        self.window_settings()
        self.add_buttons()

    def window_settings(self):
        """function to create dimensions of window and setup frames of images"""
        self.root.title("Image Classification")

        # define custom width+height for tkinter window
        tk_width = 600
        tk_height = 600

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
            font=("Arial", 16, "bold"), bg=self.base_color,
        ).pack(pady=10)

        # add a frame to display the image uploaded
        self.image_frame = tk.Frame(self.root, bg=self.base_color,
                                    width=tk_width, height=(tk_height-150))
        self.image_frame.pack(pady=(5, 5))
        self.image_frame.pack_propagate(False) # stop frame from resizing

        self.image_label = tk.Label(self.image_frame, bg=self.base_color)
        self.image_label.pack(expand=True)


    def add_buttons(self):
        """Add upload, camera and exit buttons"""
        # separate frame to house the buttons to place them in grids
        button_frame = tk.Frame(self.root, bg=self.base_color)
        button_frame.pack(pady=5, padx=5)
        # button for image upload from computer
        upload_btn = tk.Button(
            button_frame, text="Upload Image",
            command=self.upload_image,
            bg="#46C263", fg="white",# padx=20, pady=8
        )

        capture_button = tk.Button(
            button_frame, text="Camera",
            command=self.camera_capture,
            bg="#2196F3", fg="white",
        )

        predict_button = tk.Button(
            button_frame, text="Predict Class",
            command=self.predict_image,
            bg="#000000", fg="white"
        )

        # TODO: do we need an exit button
        exit_button = ttk.Button(
            button_frame, text='Exit',
            command=lambda: print("Exiting Tkinter") & root.quit(),
        )
        upload_btn.grid(row=0, column=0, padx=10, ipadx=10, ipady=5)
        capture_button.grid(row=0, column=1, padx=10, ipadx=10, ipady=5)
        predict_button.grid(row=0, column=2, padx=10, ipadx=10, ipady=5)
        exit_button.grid(row=0, column=3, padx=10, ipadx=10, ipady=5)


    def upload_image(self):
        """Upload an image from computer"""
        file_path = easygui.fileopenbox(
            title="Select an Image",
            filetypes=["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.gif"]
        )

        # # filedialog does not show thumbnails on Linux, works on windows, easygui works on both TODO:
        # file_path = filedialog.askopenfilename(
        #     filetypes=[("Image Files", "*.jpg;*.jpeg;*.png;*.bmp;*.gif")]
        # )

        if file_path:
            self.show_image(file_path)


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

    def predict_image(self):
        if not self.current_image:
            messagebox.showerror("Error", f"Choose an image first")
            print("Choose an image first")
            return

        print(f"predicting")


if __name__ == "__main__":
    root = tk.Tk()
    app = ImageInterface(root)
    root.mainloop()

    print("Goodbye")

import tkinter as tk
from tkinter import Menu, ttk, filedialog, simpledialog, messagebox
from PIL import Image, ImageTk, ImageEnhance
import cv2
import numpy as np
import os

# Default test image (from your uploaded file)
DEFAULT_TEST_PATH = "/mnt/data/3ea16dce-1d70-47e7-9826-09f454d3205a.png"

def cv2_to_pil(cv_img):
    if cv_img is None:
        return None
    if len(cv_img.shape) == 2:
        return Image.fromarray(cv_img)
    cv_rgb = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
    return Image.fromarray(cv_rgb)

def pil_to_cv2(pil_img):
    if pil_img is None:
        return None
    arr = np.array(pil_img)
    if len(arr.shape) == 2:
        return arr.copy()
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

class ImageProcessingApp(tk.Tk):
    def __init__(self):
        super().__init__()
        # keep your original title and size
        self.title("Aplikasi Pengolahan Citra Berbasis GUI - © Ai dan Jofanny (2025)")
        self.geometry("900x600")

        # image holders (OpenCV BGR numpy arrays)
        self.original_cv = None
        self.processed_cv = None
        self.history = []  # undo stack
        self.redo = []     # redo stack

        # build UI (kept your menus and frame structure, but attach commands)
        self.create_menu()
        self.create_main_frame()

        # bind shortcuts for undo/redo
        self.bind("<Control-z>", lambda e: self.undo())
        self.bind("<Control-Z>", lambda e: self.undo())
        self.bind("<Control-y>", lambda e: self.redo_action())
        self.bind("<Control-Y>", lambda e: self.redo_action())

        # if test image exists, load it
        if os.path.exists(DEFAULT_TEST_PATH):
            self.load_image(DEFAULT_TEST_PATH)

    # ---------- MENU & UI (kept your original layout) ----------
    def create_menu(self):
        menubar = Menu(self)

        # FILE MENU (attach functions)
        file_menu = Menu(menubar, tearoff=0)
        file_menu.add_command(label="Open", command=self.menu_open)
        file_menu.add_command(label="Save", command=self.menu_save)
        file_menu.add_command(label="Save As", command=self.menu_save_as)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self.quit)
        menubar.add_cascade(label="File", menu=file_menu)

        # BASIC OPS MENU
        basic_menu = Menu(menubar, tearoff=0)
        arithmetic = Menu(basic_menu, tearoff=0)
        arithmetic.add_command(label="Add (+)", command=self.arith_add)
        arithmetic.add_command(label="Subtract (-)", command=self.arith_subtract)
        arithmetic.add_command(label="Multiply (*)", command=self.arith_multiply)
        arithmetic.add_command(label="Divide (/) ", command=self.arith_divide)
        basic_menu.add_cascade(label="Arithmetic", menu=arithmetic)

        boolean = Menu(basic_menu, tearoff=0)
        boolean.add_command(label="NOT", command=self.bool_not)
        boolean.add_command(label="AND", command=self.bool_and)
        boolean.add_command(label="OR", command=self.bool_or)
        boolean.add_command(label="XOR", command=self.bool_xor)
        basic_menu.add_cascade(label="Boolean", menu=boolean)

        geometric = Menu(basic_menu, tearoff=0)
        geometric.add_command(label="Translation", command=self.geo_translate)
        geometric.add_command(label="Rotating", command=self.geo_rotate)
        geometric.add_command(label="Zooming", command=self.geo_zoom)
        geometric.add_command(label="Flipping", command=self.geo_flip)
        geometric.add_command(label="Cropping", command=self.geo_crop)
        basic_menu.add_cascade(label="Geometric", menu=geometric)

        colouring = Menu(basic_menu, tearoff=0)
        colouring.add_command(label="Binary", command=self.col_binary)
        colouring.add_command(label="Grayscale", command=self.op_grayscale)
        colouring.add_command(label="RGB", command=self.col_rgb)
        colouring.add_command(label="HSV", command=self.col_hsv)
        colouring.add_command(label="CMY", command=self.col_cmy)
        colouring.add_command(label="YUV", command=self.col_yuv)
        colouring.add_command(label="YIQ", command=self.col_yiq)
        colouring.add_command(label="Pseudocolor", command=self.col_pseudocolor)
        basic_menu.add_cascade(label="Colouring", menu=colouring)

        menubar.add_cascade(label="Basic Ops", menu=basic_menu)

        # ENHANCEMENT
        enhancement = Menu(menubar, tearoff=0)
        enhancement.add_command(label="Brightness", command=self.adjust_brightness)
        enhancement.add_command(label="Contrast", command=self.adjust_contrast)
        enhancement.add_command(label="Hist. Equalization", command=self.hist_equalize)

        # Smoothing submenu
        smoothing = Menu(enhancement, tearoff=0)
        smooth_spatial = Menu(smoothing, tearoff=0)
        smooth_spatial.add_command(label="Lowpass Filtering", command=self.lowpass_filter)
        smooth_spatial.add_command(label="Median Filtering", command=self.median_filter)
        smoothing.add_cascade(label="Spatial Domain -->", menu=smooth_spatial)

        smooth_freq = Menu(smoothing, tearoff=0)
        smooth_freq.add_command(label="ILPF", command=self.ilpf_stub)
        smooth_freq.add_command(label="BLPF", command=self.blpf_stub)
        smoothing.add_cascade(label="Frequency Domain -->", menu=smooth_freq)

        enhancement.add_cascade(label="Smoothing", menu=smoothing)

        # Sharpening submenu
        sharpening = Menu(enhancement, tearoff=0)
        sharp_spatial = Menu(sharpening, tearoff=0)
        sharp_spatial.add_command(label="Highpass Filtering", command=self.highpass_filter)
        sharp_spatial.add_command(label="Highboost Filtering", command=self.highboost)
        sharpening.add_cascade(label="Spatial Domain -->", menu=sharp_spatial)

        sharp_freq = Menu(sharpening, tearoff=0)
        sharp_freq.add_command(label="IHPF", command=self.ihpf_stub)
        sharp_freq.add_command(label="BHPF", command=self.bhpf_stub)
        sharpening.add_cascade(label="Frequency Domain -->", menu=sharp_freq)

        enhancement.add_cascade(label="Sharpening", menu=sharpening)
        enhancement.add_command(label="Geometrics", command=lambda: messagebox.showinfo("Info","Geometrics ops available under Basic Ops"))
        enhancement.add_command(label="Correction", command=lambda: messagebox.showinfo("Info","Correction placeholder"))
        menubar.add_cascade(label="Enhancement", menu=enhancement)

        # NOISE MENU
        noise_menu = Menu(menubar, tearoff=0)
        noise_menu.add_command(label="Gaussian Noise", command=self.add_gaussian_noise)
        noise_menu.add_command(label="Rayleigh Noise", command=self.add_rayleigh_noise)
        noise_menu.add_command(label="Erlang (Gamma) Noise", command=self.add_erlang_noise)
        noise_menu.add_command(label="Exponential Noise", command=self.add_exponential_noise)
        noise_menu.add_command(label="Uniform Noise", command=self.add_uniform_noise)
        noise_menu.add_command(label="Impulse Noise", command=self.add_salt_pepper)
        menubar.add_cascade(label="Noise", menu=noise_menu)

        # EDGE DETECTION
        edge_menu = Menu(menubar, tearoff=0)
        edge1 = Menu(edge_menu, tearoff=0)
        edge1.add_command(label="Sobel", command=self.edge_sobel)
        edge1.add_command(label="Prewitt", command=self.edge_prewitt)
        edge1.add_command(label="Compass", command=self.edge_compass_stub)
        edge_menu.add_cascade(label="1st Differential Gradient", menu=edge1)

        edge2 = Menu(edge_menu, tearoff=0)
        edge2.add_command(label="Laplacian", command=self.edge_laplacian)
        edge2.add_command(label="Laplacian of Gaussian (LoG)", command=self.edge_log)
        edge2.add_command(label="Canny", command=self.edge_canny)
        edge_menu.add_cascade(label="2nd Differential Gradient", menu=edge2)

        menubar.add_cascade(label="Edge Detection", menu=edge_menu)

        # SEGMENTATION
        segmentation = Menu(menubar, tearoff=0)
        segmentation.add_command(label="Thresholding", command=self.threshold_global)
        segmentation.add_command(label="Region Growing", command=self.start_region_growing_mode)
        segmentation.add_command(label="Split & Merge", command=lambda: messagebox.showinfo("Info","Split & Merge placeholder"))
        menubar.add_cascade(label="Segmentation", menu=segmentation)

        # ABOUT
        about = Menu(menubar, tearoff=0)
        about.add_command(label="Info Tim Developer", command=lambda: messagebox.showinfo("About","Aplikasi Pengolahan Citra\n© Ai & Jofanny 2025"))
        about.add_separator()
        about.add_command(label="Tutorial: Link GitHub", command=lambda: messagebox.showinfo("GitHub","(paste link)"))
        about.add_command(label="Link YouTube", command=lambda: messagebox.showinfo("YouTube","(paste link)"))
        menubar.add_cascade(label="About", menu=about)

        self.config(menu=menubar)

    def create_main_frame(self):
        frame = ttk.Frame(self, padding=10)
        frame.pack(fill="both", expand=True)

        # Two panels: Original and Processed
        main = ttk.Frame(frame)
        main.pack(fill="both", expand=True)

        left = ttk.LabelFrame(main, text="Original", width=380)
        left.pack(side="left", fill="both", expand=True, padx=4, pady=4)
        self.orig_label = ttk.Label(left)
        self.orig_label.pack(fill="both", expand=True)

        right = ttk.LabelFrame(main, text="Processed", width=380)
        right.pack(side="right", fill="both", expand=True, padx=4, pady=4)
        self.proc_label = ttk.Label(right)
        self.proc_label.pack(fill="both", expand=True)

        # status bar
        self.status_var = tk.StringVar(value="Ready")
        status = ttk.Label(self, textvariable=self.status_var, relief="sunken", anchor="w")
        status.pack(side="bottom", fill="x")

    # ------------- I/O -------------
    def menu_open(self):
        path = filedialog.askopenfilename(filetypes=[("Image files","*.png;*.jpg;*.jpeg;*.bmp;*.tif;*.tiff")])
        if path:
            self.load_image(path)

    def load_image(self, path):
        try:
            arr = np.fromfile(path, dtype=np.uint8)
            cv_img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
            if cv_img is None:
                raise ValueError("Cannot decode image")
            if len(cv_img.shape) == 2:
                cv_img = cv2.cvtColor(cv_img, cv2.COLOR_GRAY2BGR)
            self.original_cv = cv_img.copy()
            self.processed_cv = cv_img.copy()
            self.history = []
            self.redo = []
            self.update_panels()
            self.status_var.set(f"Loaded: {os.path.basename(path)}")
        except Exception as e:
            messagebox.showerror("Error", f"Gagal membuka gambar:\n{e}")


    def menu_save(self):
        if self.processed_cv is None:
            messagebox.showwarning("Warning","Tidak ada gambar untuk disimpan.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG","*.png"),("JPEG","*.jpg;+.jpeg"),("BMP","*.bmp")])
        if not path:
            return
        ext = os.path.splitext(path)[1].lower()
        ok, buf = cv2.imencode(ext, self.processed_cv)
        if ok:
            buf.tofile(path)
            self.status_var.set(f"Saved: {path}")
        else:
            messagebox.showerror("Error","Gagal menyimpan.")

    def menu_save_as(self):
        self.menu_save()

    # ------------- Display -------------
    def update_panels(self):
        # original
        if self.original_cv is not None:
            pil = cv2_to_pil(self.original_cv)
            pil = self._fit_image_for_label(pil, self.orig_label)
            self._set_label_image(self.orig_label, pil)
        else:
            self.orig_label.config(image="", text="")

        # processed
        if self.processed_cv is not None:
            pil = cv2_to_pil(self.processed_cv)
            pil = self._fit_image_for_label(pil, self.proc_label)
            self._set_label_image(self.proc_label, pil)
        else:
            self.proc_label.config(image="", text="")

    def _fit_image_for_label(self, pil_img, label):
        w = label.winfo_width() or 360
        h = label.winfo_height() or 360

        # Fix untuk Pillow versi baru
        try:
            resample = Image.Resampling.LANCZOS
        except AttributeError:
            resample = Image.LANCZOS  # fallback untuk versi lama

        pil_img.thumbnail((w, h), resample)
        return pil_img


    def _set_label_image(self, label, pil_img):
        tkimg = ImageTk.PhotoImage(pil_img)
        label.image = tkimg
        label.config(image=tkimg)

    # ------------- History -------------
    def push_history(self):
        if self.processed_cv is not None:
            self.history.append(self.processed_cv.copy())
            # clear redo whenever a new action is made
            self.redo.clear()
            if len(self.history) > 20:
                self.history.pop(0)

    def undo(self):
        if self.history:
            # move current state to redo, then restore last history
            if self.processed_cv is not None:
                self.redo.append(self.processed_cv.copy())
            self.processed_cv = self.history.pop()
            self.update_panels()
            self.status_var.set("Undo")
        else:
            self.status_var.set("No more undo")

    def redo_action(self):
        if self.redo:
            # move current state to history, then restore last redo
            if self.processed_cv is not None:
                self.history.append(self.processed_cv.copy())
            self.processed_cv = self.redo.pop()
            self.update_panels()
            self.status_var.set("Redo")
        else:
            self.status_var.set("No more redo")

    def reset_to_original(self):
        if self.original_cv is not None:
            self.processed_cv = self.original_cv.copy()
            self.history = []
            self.redo = []
            self.update_panels()
            self.status_var.set("Reset to original")

    # ------------- Basic operations implementations -------------
    def op_grayscale(self):
        if self.processed_cv is None: return
        self.push_history()
        gray = cv2.cvtColor(self.processed_cv, cv2.COLOR_BGR2GRAY)
        self.processed_cv = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        self.update_panels()
        self.status_var.set("Converted to grayscale")

    def col_binary(self):
        if self.processed_cv is None: return
        self.push_history()
        gray = cv2.cvtColor(self.processed_cv, cv2.COLOR_BGR2GRAY)
        _, th = cv2.threshold(gray, 128, 255, cv2.THRESH_BINARY)
        self.processed_cv = cv2.cvtColor(th, cv2.COLOR_GRAY2BGR)
        self.update_panels()
        self.status_var.set("Binary conversion")

    def col_rgb(self):
        if self.processed_cv is None: return
        self.push_history()
        # no-op placeholder: display as-is
        self.status_var.set("RGB view (original)")

    def col_hsv(self):
        if self.processed_cv is None: return
        self.push_history()
        hsv = cv2.cvtColor(self.processed_cv, cv2.COLOR_BGR2HSV)
        hsv_bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        self.processed_cv = hsv_bgr
        self.update_panels()
        self.status_var.set("Converted to HSV (visualized)")

    def col_cmy(self):
        if self.processed_cv is None: return
        self.push_history()
        b,g,r = cv2.split(self.processed_cv)
        # CMY approximate
        c = 255 - r
        m = 255 - g
        y = 255 - b
        self.processed_cv = cv2.merge([y,m,c])
        self.update_panels()
        self.status_var.set("CMY displayed (approx)")

    def col_yuv(self):
        if self.processed_cv is None: return
        self.push_history()
        yuv = cv2.cvtColor(self.processed_cv, cv2.COLOR_BGR2YUV)
        yuv_bgr = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)
        self.processed_cv = yuv_bgr
        self.update_panels()
        self.status_var.set("YUV (visualized)")

    def col_yiq(self):
        if self.processed_cv is None: return
        self.push_history()
        # approximate conversion
        b,g,r = cv2.split(self.processed_cv.astype(np.float32)/255.0)
        y = 0.299*r + 0.587*g + 0.114*b
        i = 0.596*r - 0.274*g - 0.322*b
        q = 0.211*r - 0.523*g + 0.312*b
        arr = np.stack([y, (i+0.6)/1.2, (q+0.6)/1.2], axis=2)
        arr = np.clip(arr*255, 0, 255).astype(np.uint8)
        self.processed_cv = arr
        self.update_panels()
        self.status_var.set("YIQ displayed (approx)")

    def col_pseudocolor(self):
        if self.processed_cv is None: return
        self.push_history()
        gray = cv2.cvtColor(self.processed_cv, cv2.COLOR_BGR2GRAY)
        pseudo = cv2.applyColorMap(gray, cv2.COLORMAP_JET)
        self.processed_cv = pseudo
        self.update_panels()
        self.status_var.set("Pseudocolor applied")

    # ------------- Arithmetic & Boolean -------------
    def arith_add(self):
        if self.processed_cv is None: return
        val = simpledialog.askinteger("Add", "Add constant (0-255):", minvalue=0, maxvalue=255, initialvalue=10)
        if val is None: return
        self.push_history()
        self.processed_cv = cv2.add(self.processed_cv, val)
        self.update_panels()
        self.status_var.set(f"Added {val}")

    def arith_subtract(self):
        if self.processed_cv is None: return
        val = simpledialog.askinteger("Subtract", "Subtract constant (0-255):", minvalue=0, maxvalue=255, initialvalue=10)
        if val is None: return
        self.push_history()
        self.processed_cv = cv2.subtract(self.processed_cv, val)
        self.update_panels()
        self.status_var.set(f"Subtracted {val}")

    def arith_multiply(self):
        if self.processed_cv is None: return
        val = simpledialog.askfloat("Multiply", "Multiply factor (0.0-5.0):", minvalue=0.0, maxvalue=10.0, initialvalue=1.2)
        if val is None: return
        self.push_history()
        res = np.clip(self.processed_cv.astype(np.float32) * val, 0, 255).astype(np.uint8)
        self.processed_cv = res
        self.update_panels()
        self.status_var.set(f"Multiplied by {val}")

    def arith_divide(self):
        if self.processed_cv is None: return
        val = simpledialog.askfloat("Divide", "Divide by (non-zero):", minvalue=0.001, maxvalue=1000.0, initialvalue=1.0)
        if val is None or val == 0: return
        self.push_history()
        res = np.clip(self.processed_cv.astype(np.float32) / val, 0, 255).astype(np.uint8)
        self.processed_cv = res
        self.update_panels()
        self.status_var.set(f"Divided by {val}")

    def bool_not(self):
        if self.processed_cv is None: return
        self.push_history()
        self.processed_cv = cv2.bitwise_not(self.processed_cv)
        self.update_panels()
        self.status_var.set("NOT applied")

    def bool_and(self):
        if self.processed_cv is None: return
        path = filedialog.askopenfilename(title="Select second image for AND", filetypes=[("Images","*.png;*.jpg;*.jpeg;*.bmp")])
        if not path: return
        arr = np.fromfile(path, dtype=np.uint8)
        other = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if other is None: return
        other = cv2.resize(other, (self.processed_cv.shape[1], self.processed_cv.shape[0]))
        self.push_history()
        self.processed_cv = cv2.bitwise_and(self.processed_cv, other)
        self.update_panels()
        self.status_var.set("AND applied with selected image")

    def bool_or(self):
        if self.processed_cv is None: return
        path = filedialog.askopenfilename(title="Select second image for OR", filetypes=[("Images","*.png;*.jpg;*.jpeg;*.bmp")])
        if not path: return
        arr = np.fromfile(path, dtype=np.uint8)
        other = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if other is None: return
        other = cv2.resize(other, (self.processed_cv.shape[1], self.processed_cv.shape[0]))
        self.push_history()
        self.processed_cv = cv2.bitwise_or(self.processed_cv, other)
        self.update_panels()
        self.status_var.set("OR applied with selected image")

    def bool_xor(self):
        if self.processed_cv is None: return
        path = filedialog.askopenfilename(title="Select second image for XOR", filetypes=[("Images","*.png;*.jpg;*.jpeg;*.bmp")])
        if not path: return
        arr = np.fromfile(path, dtype=np.uint8)
        other = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if other is None: return
        other = cv2.resize(other, (self.processed_cv.shape[1], self.processed_cv.shape[0]))
        self.push_history()
        self.processed_cv = cv2.bitwise_xor(self.processed_cv, other)
        self.update_panels()
        self.status_var.set("XOR applied with selected image")

    # ------------- Geometric -------------
    def geo_translate(self):
        if self.processed_cv is None: return
        dx = simpledialog.askinteger("Translate", "dx (+ right):", initialvalue=20)
        dy = simpledialog.askinteger("Translate", "dy (+ down):", initialvalue=20)
        if dx is None or dy is None: return
        self.push_history()
        h,w = self.processed_cv.shape[:2]
        M = np.float32([[1,0,dx],[0,1,dy]])
        dst = cv2.warpAffine(self.processed_cv, M, (w,h))
        self.processed_cv = dst
        self.update_panels()
        self.status_var.set(f"Translated by ({dx},{dy})")

    def geo_rotate(self):
        if self.processed_cv is None: return
        angle = simpledialog.askfloat("Rotate", "Angle (deg):", initialvalue=15.0)
        if angle is None: return
        self.push_history()
        h,w = self.processed_cv.shape[:2]
        M = cv2.getRotationMatrix2D((w/2,h/2), angle, 1.0)
        dst = cv2.warpAffine(self.processed_cv, M, (w,h))
        self.processed_cv = dst
        self.update_panels()
        self.status_var.set(f"Rotated {angle}°")

    def geo_zoom(self):
        if self.processed_cv is None: return
        factor = simpledialog.askfloat("Zoom", "Scale factor (0.1-5.0):", minvalue=0.1, maxvalue=5.0, initialvalue=1.2)
        if factor is None: return
        self.push_history()
        h,w = self.processed_cv.shape[:2]
        dst = cv2.resize(self.processed_cv, (int(w*factor), int(h*factor)), interpolation=cv2.INTER_LINEAR)
        # fit back to original canvas size for display consistency
        dst = cv2.resize(dst, (w,h), interpolation=cv2.INTER_AREA)
        self.processed_cv = dst
        self.update_panels()
        self.status_var.set(f"Zoom x{factor}")

    def geo_flip(self):
        if self.processed_cv is None: return
        mode = simpledialog.askstring("Flip", "Mode (h=horizontal, v=vertical, hv=both):", initialvalue="h")
        if not mode: return
        self.push_history()
        if mode == "h":
            dst = cv2.flip(self.processed_cv, 1)
        elif mode == "v":
            dst = cv2.flip(self.processed_cv, 0)
        else:
            dst = cv2.flip(self.processed_cv, -1)
        self.processed_cv = dst
        self.update_panels()
        self.status_var.set(f"Flipped mode={mode}")

    def geo_crop(self):
        if self.processed_cv is None: return
        x1 = simpledialog.askinteger("Crop", "x1 (left):", initialvalue=0, minvalue=0)
        y1 = simpledialog.askinteger("Crop", "y1 (top):", initialvalue=0, minvalue=0)
        x2 = simpledialog.askinteger("Crop", "x2 (right):", initialvalue=self.processed_cv.shape[1], minvalue=0)
        y2 = simpledialog.askinteger("Crop", "y2 (bottom):", initialvalue=self.processed_cv.shape[0], minvalue=0)
        if None in (x1,y1,x2,y2): return
        self.push_history()
        x1,x2 = sorted([max(0,x1),min(self.processed_cv.shape[1],x2)])
        y1,y2 = sorted([max(0,y1),min(self.processed_cv.shape[0],y2)])
        self.processed_cv = self.processed_cv[y1:y2, x1:x2]
        self.update_panels()
        self.status_var.set(f"Cropped to ({x1},{y1})-({x2},{y2})")

    # ------------- Enhancement -------------
    def adjust_brightness(self):
        if self.processed_cv is None: return
        factor = simpledialog.askfloat("Brightness", "Factor (0.0 - 3.0):", initialvalue=1.2)
        if factor is None: return
        self.push_history()
        pil = cv2_to_pil(self.processed_cv)
        out = ImageEnhance.Brightness(pil).enhance(factor)
        self.processed_cv = pil_to_cv2(out)
        self.update_panels()
        self.status_var.set(f"Brightness x{factor}")

    def adjust_contrast(self):
        if self.processed_cv is None: return
        factor = simpledialog.askfloat("Contrast", "Factor (0.0 - 3.0):", initialvalue=1.3)
        if factor is None: return
        self.push_history()
        pil = cv2_to_pil(self.processed_cv)
        out = ImageEnhance.Contrast(pil).enhance(factor)
        self.processed_cv = pil_to_cv2(out)
        self.update_panels()
        self.status_var.set(f"Contrast x{factor}")

    def hist_equalize(self):
        if self.processed_cv is None: return
        self.push_history()
        ycrcb = cv2.cvtColor(self.processed_cv, cv2.COLOR_BGR2YCrCb)
        y,cr,cb = cv2.split(ycrcb)
        y_eq = cv2.equalizeHist(y)
        merged = cv2.merge([y_eq, cr, cb])
        self.processed_cv = cv2.cvtColor(merged, cv2.COLOR_YCrCb2BGR)
        self.update_panels()
        self.status_var.set("Histogram Equalized (Y channel)")

    def lowpass_filter(self):
        if self.processed_cv is None: return
        k = simpledialog.askinteger("Lowpass", "Kernel size (odd):", initialvalue=5, minvalue=1)
        if k is None: return
        if k%2==0: k+=1
        self.push_history()
        self.processed_cv = cv2.GaussianBlur(self.processed_cv, (k,k), 0)
        self.update_panels()
        self.status_var.set(f"Lowpass Gaussian k={k}")

    def median_filter(self):
        if self.processed_cv is None: return
        k = simpledialog.askinteger("Median", "Kernel size (odd):", initialvalue=3, minvalue=1)
        if k is None: return
        if k%2==0: k+=1
        self.push_history()
        self.processed_cv = cv2.medianBlur(self.processed_cv, k)
        self.update_panels()
        self.status_var.set(f"Median k={k}")

    def highboost(self):
        if self.processed_cv is None: return
        amount = simpledialog.askfloat("Highboost", "Amount:", initialvalue=1.5)
        if amount is None: return
        self.push_history()
        blurred = cv2.GaussianBlur(self.processed_cv, (5,5), 0)
        mask = cv2.subtract(self.processed_cv, blurred)
        boosted = cv2.addWeighted(self.processed_cv, 1.0, mask, amount, 0)
        self.processed_cv = np.clip(boosted,0,255).astype(np.uint8)
        self.update_panels()
        self.status_var.set(f"Highboost amount={amount}")

    def highpass_filter(self):
        if self.processed_cv is None: return
        self.push_history()
        kernel = np.array([[-1,-1,-1],[-1,8,-1],[-1,-1,-1]])
        hp = cv2.filter2D(self.processed_cv, -1, kernel)
        self.processed_cv = cv2.normalize(hp, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        self.update_panels()
        self.status_var.set("Highpass filter applied")

    # stubs for frequency domain ops (implementing full DFT UI is longer)
    def ilpf_stub(self):
        messagebox.showinfo("ILPF", "ILPF (frequency) placeholder — can implement DFT-based filter later.")

    def blpf_stub(self):
        messagebox.showinfo("BLPF", "BLPF (frequency) placeholder — can implement DFT-based filter later.")

    def ihpf_stub(self):
        messagebox.showinfo("IHPF", "IHPF (frequency) placeholder — can implement DFT-based filter later.")

    def bhpf_stub(self):
        messagebox.showinfo("BHPF", "BHPF (frequency) placeholder — can implement DFT-based filter later.")

    # ------------- Noise -------------
    def add_gaussian_noise(self):
        if self.processed_cv is None: return
        mean = simpledialog.askfloat("Gaussian Noise", "Mean:", initialvalue=0.0)
        sigma = simpledialog.askfloat("Gaussian Noise", "Sigma:", initialvalue=10.0)
        if sigma is None: return
        self.push_history()
        img = self.processed_cv.astype(np.float32)
        noise = np.random.normal(mean, sigma, img.shape).astype(np.float32)
        out = np.clip(img + noise, 0, 255).astype(np.uint8)
        self.processed_cv = out
        self.update_panels()
        self.status_var.set(f"Gaussian noise σ={sigma}")

    def add_rayleigh_noise(self):
        if self.processed_cv is None: return
        scale = simpledialog.askfloat("Rayleigh", "Scale:", initialvalue=10.0)
        if scale is None: return
        self.push_history()
        noise = np.random.rayleigh(scale, self.processed_cv.shape).astype(np.float32)
        out = np.clip(self.processed_cv.astype(np.float32) + noise, 0,255).astype(np.uint8)
        self.processed_cv = out
        self.update_panels()
        self.status_var.set("Rayleigh noise added")

    def add_erlang_noise(self):
        if self.processed_cv is None: return
        k = simpledialog.askinteger("Erlang (Gamma)", "k (shape):", initialvalue=2, minvalue=1)
        theta = simpledialog.askfloat("Erlang (Gamma)", "theta (scale):", initialvalue=5.0)
        if k is None or theta is None: return
        self.push_history()
        noise = np.random.gamma(k, theta, self.processed_cv.shape).astype(np.float32)
        out = np.clip(self.processed_cv.astype(np.float32) + noise,0,255).astype(np.uint8)
        self.processed_cv = out
        self.update_panels()
        self.status_var.set("Erlang/Gamma noise added")

    def add_exponential_noise(self):
        if self.processed_cv is None: return
        scale = simpledialog.askfloat("Exponential", "Scale:", initialvalue=10.0)
        if scale is None: return
        self.push_history()
        noise = np.random.exponential(scale, self.processed_cv.shape).astype(np.float32)
        out = np.clip(self.processed_cv.astype(np.float32) + noise,0,255).astype(np.uint8)
        self.processed_cv = out
        self.update_panels()
        self.status_var.set("Exponential noise added")

    def add_uniform_noise(self):
        if self.processed_cv is None: return
        low = simpledialog.askfloat("Uniform", "Low:", initialvalue=-10)
        high = simpledialog.askfloat("Uniform", "High:", initialvalue=10)
        if low is None or high is None: return
        self.push_history()
        noise = np.random.uniform(low, high, self.processed_cv.shape).astype(np.float32)
        out = np.clip(self.processed_cv.astype(np.float32) + noise,0,255).astype(np.uint8)
        self.processed_cv = out
        self.update_panels()
        self.status_var.set("Uniform noise added")

    def add_salt_pepper(self):
        if self.processed_cv is None: return
        prob = simpledialog.askfloat("Salt & Pepper", "Probability (0-0.5):", initialvalue=0.02, minvalue=0.0, maxvalue=0.5)
        if prob is None: return
        self.push_history()
        img = self.processed_cv.copy()
        rnd = np.random.rand(img.shape[0], img.shape[1])
        img[rnd < prob/2] = 255
        img[rnd > 1 - prob/2] = 0
        self.processed_cv = img
        self.update_panels()
        self.status_var.set(f"Salt & Pepper p={prob}")

    # ------------- Edge Detection -------------
    def edge_sobel(self):
        if self.processed_cv is None: return
        self.push_history()
        gray = cv2.cvtColor(self.processed_cv, cv2.COLOR_BGR2GRAY)
        sx = cv2.Sobel(gray, cv2.CV_64F,1,0,ksize=3)
        sy = cv2.Sobel(gray, cv2.CV_64F,0,1,ksize=3)
        mag = np.sqrt(sx*sx + sy*sy)
        mag = np.uint8(np.clip(mag / (mag.max()+1e-8) * 255,0,255))
        self.processed_cv = cv2.cvtColor(mag, cv2.COLOR_GRAY2BGR)
        self.update_panels()
        self.status_var.set("Sobel applied")

    def edge_prewitt(self):
        if self.processed_cv is None: return
        self.push_history()
        gray = cv2.cvtColor(self.processed_cv, cv2.COLOR_BGR2GRAY).astype(np.float32)
        kx = np.array([[1,0,-1],[1,0,-1],[1,0,-1]], dtype=np.float32)
        ky = np.array([[1,1,1],[0,0,0],[-1,-1,-1]], dtype=np.float32)
        sx = cv2.filter2D(gray, -1, kx)
        sy = cv2.filter2D(gray, -1, ky)
        mag = np.sqrt(sx*sx + sy*sy)
        mag = np.uint8(np.clip(mag/(mag.max()+1e-8)*255,0,255))
        self.processed_cv = cv2.cvtColor(mag, cv2.COLOR_GRAY2BGR)
        self.update_panels()
        self.status_var.set("Prewitt applied")

    def edge_compass_stub(self):
        messagebox.showinfo("Compass", "Compass operator placeholder (can add Kirsch/Robinson later).")

    def edge_laplacian(self):
        if self.processed_cv is None: return
        self.push_history()
        gray = cv2.cvtColor(self.processed_cv, cv2.COLOR_BGR2GRAY)
        lap = cv2.Laplacian(gray, cv2.CV_64F)
        mag = np.uint8(np.clip(np.abs(lap)/(np.abs(lap).max()+1e-8)*255,0,255))
        self.processed_cv = cv2.cvtColor(mag, cv2.COLOR_GRAY2BGR)
        self.update_panels()
        self.status_var.set("Laplacian applied")

    def edge_log(self):
        if self.processed_cv is None: return
        self.push_history()
        gray = cv2.cvtColor(self.processed_cv, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5,5), 0)
        lap = cv2.Laplacian(blurred, cv2.CV_64F)
        mag = np.uint8(np.clip(np.abs(lap)/(np.abs(lap).max()+1e-8)*255,0,255))
        self.processed_cv = cv2.cvtColor(mag, cv2.COLOR_GRAY2BGR)
        self.update_panels()
        self.status_var.set("LoG applied")

    def edge_canny(self):
        if self.processed_cv is None: return
        t1 = simpledialog.askinteger("Canny", "Lower threshold:", initialvalue=50)
        t2 = simpledialog.askinteger("Canny", "Upper threshold:", initialvalue=150)
        if t1 is None or t2 is None: return
        self.push_history()
        gray = cv2.cvtColor(self.processed_cv, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, t1, t2)
        self.processed_cv = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        self.update_panels()
        self.status_var.set(f"Canny ({t1},{t2}) applied")

    # ------------- Segmentation -------------
    def threshold_global(self):
        if self.processed_cv is None: return
        val = simpledialog.askinteger("Threshold", "Value (0-255):", initialvalue=128)
        if val is None: return
        self.push_history()
        gray = cv2.cvtColor(self.processed_cv, cv2.COLOR_BGR2GRAY)
        _, th = cv2.threshold(gray, val, 255, cv2.THRESH_BINARY)
        self.processed_cv = cv2.cvtColor(th, cv2.COLOR_GRAY2BGR)
        self.update_panels()
        self.status_var.set(f"Threshold at {val}")

    def threshold_otsu(self):
        if self.processed_cv is None: return
        self.push_history()
        gray = cv2.cvtColor(self.processed_cv, cv2.COLOR_BGR2GRAY)
        _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        self.processed_cv = cv2.cvtColor(th, cv2.COLOR_GRAY2BGR)
        self.update_panels()
        self.status_var.set("Otsu threshold applied")

    def start_region_growing_mode(self):
        if self.processed_cv is None:
            messagebox.showinfo("Info","Load an image first.")
            return
        messagebox.showinfo("Region Growing","Click inside the Processed panel to choose seed.")
        self.proc_label.bind("<Button-1>", self._on_proc_click_for_region)

    def _on_proc_click_for_region(self, event):
        self.proc_label.unbind("<Button-1>")
        if not hasattr(self.proc_label, "image") or self.proc_label.image is None:
            return
        tk_img = self.proc_label.image
        w_display, h_display = tk_img.width(), tk_img.height()
        w_widget, h_widget = self.proc_label.winfo_width(), self.proc_label.winfo_height()
        x0 = (w_widget - w_display)//2 if w_widget > w_display else 0
        y0 = (h_widget - h_display)//2 if h_widget > h_display else 0
        x = int((event.x - x0) * (self.processed_cv.shape[1] / w_display))
        y = int((event.y - y0) * (self.processed_cv.shape[0] / h_display))
        x = np.clip(x,0,self.processed_cv.shape[1]-1)
        y = np.clip(y,0,self.processed_cv.shape[0]-1)
        tol = simpledialog.askinteger("Region Growing", "Tolerance (0-255):", initialvalue=20)
        if tol is None: return
        self.push_history()
        mask = np.zeros((self.processed_cv.shape[0]+2, self.processed_cv.shape[1]+2), np.uint8)
        lo = (tol,)*3
        hi = (tol,)*3
        cv2.floodFill(self.processed_cv, mask, (x,y), (0,0,255), lo, hi, flags=cv2.FLOODFILL_FIXED_RANGE)
        self.update_panels()
        self.status_var.set(f"Region grown at ({x},{y}) tol={tol}")

if __name__ == "__main__":
    app = ImageProcessingApp()
    app.mainloop()

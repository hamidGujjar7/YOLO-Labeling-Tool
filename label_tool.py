import tkinter as tk
import tkinter.font as tkfont
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk, ImageDraw
import json
from pathlib import Path
from ultralytics import YOLO

BG_DARK      = "#1a1a2e"
BG_PANEL     = "#16213e"
BG_CARD      = "#0f3460"
ACCENT       = "#e94560"
ACCENT2      = "#533483"
TEXT_PRIMARY = "#eaeaea"
TEXT_MUTED   = "#a0aec0"
BTN_GREEN    = "#00b894"
BTN_YELLOW   = "#fdcb6e"
BTN_ORANGE   = "#e17055"
BTN_BLUE     = "#0984e3"
BTN_PURPLE   = "#6c5ce7"
BTN_RED      = "#d63031"
CANVAS_BG    = "#0d1117"


class YOLOLabelTool:
    def __init__(self, root):
        self.root = root
        self.root.title("YOLO Labeling Tool")
        self.root.geometry("1280x820")
        self.root.configure(bg=BG_DARK)

        self._init_fonts()

        self.image_list = []
        self.current_image_idx = None
        self.current_image_path = None
        self.current_image = None
        self.current_photo = None
        self.image_dir = None
        self.output_dir = None
        self.scale_factor = 1.0
        self.display_width = 0
        self.display_height = 0

        self.annotations = []
        self.current_box = None
        self.drag_start = None
        self.dragging_handle = None
        self.selected_box_idx = None

        self.num_keypoint_classes = 0

        self.key_counter = self.load_key_counter()

        self.model = None
        self.model_path = None
        self.model_names = {}
        self.inference_params = {
            'conf': 0.5,
            'iou': 0.4,
            'show': False,
            'save': False
        }

        self.setup_ui()

    def _init_fonts(self):
        self.font_title   = tkfont.Font(family="Segoe UI", size=14, weight="bold")
        self.font_bold    = tkfont.Font(family="Segoe UI", size=9,  weight="bold")
        self.font_normal  = tkfont.Font(family="Segoe UI", size=9)
        self.font_small   = tkfont.Font(family="Segoe UI", size=8)
        self.font_large   = tkfont.Font(family="Segoe UI", size=10, weight="bold")
        self.font_italic  = tkfont.Font(family="Segoe UI", size=9,  slant="italic")

    def load_key_counter(self):
        counter_file = Path("yolo_gui/key_counter.json")
        if counter_file.exists():
            with open(counter_file, 'r') as f:
                data = json.load(f)
                return data.get('counter', 0)
        return 0

    def save_key_counter(self):
        counter_file = Path("yolo_gui/key_counter.json")
        counter_file.parent.mkdir(exist_ok=True)
        with open(counter_file, 'w') as f:
            json.dump({'counter': self.key_counter}, f)

    def get_class_color(self, class_id):
        colors = ['#e94560', '#0984e3', '#00b894', '#fdcb6e', '#00cec9',
                  '#6c5ce7', '#fd79a8', '#a29bfe', '#55efc4', '#ffeaa7',
                  '#74b9ff', '#fab1a0']
        return colors[class_id % len(colors)]

    def make_button(self, parent, text, command, bg=BTN_BLUE, fg=TEXT_PRIMARY, **kwargs):
        btn = tk.Button(
            parent, text=text, command=command,
            bg=bg, fg=fg, activebackground=ACCENT, activeforeground="white",
            relief=tk.FLAT, bd=0, padx=8, pady=5,
            font=self.font_bold, cursor="hand2",
            **kwargs
        )
        btn.bind("<Enter>", lambda e: btn.config(bg=ACCENT))
        btn.bind("<Leave>", lambda e: btn.config(bg=bg))
        return btn

    def setup_ui(self):
        title_bar = tk.Frame(self.root, bg=BG_CARD, height=48)
        title_bar.pack(fill=tk.X)
        title_bar.pack_propagate(False)
        tk.Label(
            title_bar, text="  YOLO Labeling Tool",
            bg=BG_CARD, fg=ACCENT, font=self.font_title
        ).pack(side=tk.LEFT, padx=16, pady=8)

        main_frame = tk.Frame(self.root, bg=BG_DARK)
        main_frame.pack(fill=tk.BOTH, expand=True)

        left_frame = tk.Frame(main_frame, width=260, bg=BG_PANEL)
        left_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(8, 4), pady=8)
        left_frame.pack_propagate(False)

        middle_frame = tk.Frame(main_frame, bg=BG_DARK)
        middle_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=4, pady=8)

        self.canvas = tk.Canvas(middle_frame, bg=CANVAS_BG, cursor='cross',
                                highlightthickness=2, highlightbackground=ACCENT2)
        self.canvas.pack(fill=tk.BOTH, expand=True)

        self.canvas.bind('<Button-1>', self.on_mouse_down)
        self.canvas.bind('<B1-Motion>', self.on_mouse_drag)
        self.canvas.bind('<ButtonRelease-1>', self.on_mouse_up)
        self.canvas.bind('<Motion>', self.on_mouse_move)

        right_frame = tk.Frame(main_frame, width=210, bg=BG_PANEL)
        right_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=(4, 8), pady=8)
        right_frame.pack_propagate(False)

        list_lf = tk.LabelFrame(
            right_frame, text="  Images", padx=5, pady=5,
            bg=BG_PANEL, fg=ACCENT, font=self.font_bold,
            bd=1, relief=tk.GROOVE, labelanchor="nw"
        )
        list_lf.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        list_scroll = tk.Scrollbar(list_lf, bg=BG_CARD, troughcolor=BG_DARK)
        list_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        self.image_listbox = tk.Listbox(
            list_lf, yscrollcommand=list_scroll.set,
            bg=BG_DARK, fg=TEXT_PRIMARY, selectbackground=ACCENT,
            selectforeground="white", activestyle="none",
            font=self.font_normal, bd=0, highlightthickness=0
        )
        self.image_listbox.pack(fill=tk.BOTH, expand=True)
        list_scroll.config(command=self.image_listbox.yview)
        self.image_listbox.bind('<<ListboxSelect>>', self.on_image_select)

        def section(parent, title):
            lf = tk.LabelFrame(
                parent, text=f"  {title}", padx=8, pady=6,
                bg=BG_PANEL, fg=ACCENT, font=self.font_bold,
                bd=1, relief=tk.GROOVE
            )
            lf.pack(fill=tk.X, padx=4, pady=(6, 2))
            return lf

        mode_frame = section(left_frame, "Annotation Mode")
        self.mode_var = tk.StringVar(value="box")
        style = ttk.Style()
        style.theme_use("default")
        style.configure("Dark.TCombobox",
                        fieldbackground=BG_DARK, background=BG_CARD,
                        foreground=TEXT_PRIMARY, selectbackground=ACCENT,
                        arrowcolor=ACCENT)
        mode_dropdown = ttk.Combobox(
            mode_frame, textvariable=self.mode_var,
            values=["box", "keypoint"], state="readonly",
            style="Dark.TCombobox"
        )
        mode_dropdown.pack(fill=tk.X)
        mode_dropdown.bind('<<ComboboxSelected>>', self.on_mode_change)

        label_frame = section(left_frame, "Class Settings")
        tk.Label(label_frame, text="Box / Keypoint Class:",
                 bg=BG_PANEL, fg=TEXT_MUTED, font=self.font_small).pack(anchor=tk.W)
        self.class_var = tk.StringVar(value="0")
        tk.Entry(label_frame, textvariable=self.class_var,
                 bg=BG_DARK, fg=TEXT_PRIMARY, insertbackground=ACCENT,
                 relief=tk.FLAT, bd=4).pack(fill=tk.X, pady=(2, 6))

        tk.Label(label_frame, text="Num Keypoint Classes:",
                 bg=BG_PANEL, fg=TEXT_MUTED, font=self.font_small).pack(anchor=tk.W)
        self.num_kp_classes_var = tk.StringVar(value="0")
        tk.Entry(label_frame, textvariable=self.num_kp_classes_var,
                 bg=BG_DARK, fg=TEXT_PRIMARY, insertbackground=ACCENT,
                 relief=tk.FLAT, bd=4).pack(fill=tk.X, pady=(2, 0))

        dir_frame = section(left_frame, "Directory")
        self.make_button(dir_frame, "Load Image Directory",
                         self.load_directory, bg=BTN_BLUE).pack(fill=tk.X, pady=3)
        self.make_button(dir_frame, "Set Output Directory",
                         self.set_output_directory, bg=BTN_PURPLE).pack(fill=tk.X, pady=3)

        model_frame = section(left_frame, "YOLO Model")
        self.make_button(model_frame, "Load Model",
                         self.load_model, bg=BTN_BLUE).pack(fill=tk.X, pady=3)
        self.make_button(model_frame, "Run Inference",
                         self.run_inference, bg=BTN_GREEN).pack(fill=tk.X, pady=3)
        self.make_button(model_frame, "Inference Settings",
                         self.open_inference_settings, bg=ACCENT2).pack(fill=tk.X, pady=3)

        action_frame = section(left_frame, "Actions")
        self.make_button(action_frame, "Clear Annotations",
                         self.clear_annotations, bg=BTN_ORANGE).pack(fill=tk.X, pady=3)
        self.make_button(action_frame, "Delete Selected Box",
                         self.delete_selected, bg=BTN_RED).pack(fill=tk.X, pady=3)
        self.make_button(action_frame, "Clear Box Keypoints",
                         self.clear_box_keypoints, bg=ACCENT2).pack(fill=tk.X, pady=3)
        self.make_button(action_frame, "Save & Next",
                         self.save_and_next, bg=BTN_GREEN).pack(fill=tk.X, pady=3)

        status_frame = tk.Frame(self.root, bg=BG_CARD, height=28)
        status_frame.pack(side=tk.BOTTOM, fill=tk.X)
        status_frame.pack_propagate(False)
        self.status_var = tk.StringVar(value="Ready - load a directory to begin.")
        tk.Label(
            status_frame, textvariable=self.status_var,
            bg=BG_CARD, fg=TEXT_MUTED, font=self.font_normal,
            anchor=tk.W, padx=12
        ).pack(fill=tk.BOTH, expand=True)

    def load_directory(self):
        directory = filedialog.askdirectory(title="Select Image Directory")
        if not directory:
            return

        self.image_dir = Path(directory)
        self.image_list = []

        for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
            self.image_list.extend(list(self.image_dir.glob(ext)))
            self.image_list.extend(list(self.image_dir.glob(ext.upper())))

        self.image_list.sort()

        self.image_listbox.delete(0, tk.END)
        for img_path in self.image_list:
            self.image_listbox.insert(tk.END, img_path.name)

        self.status_var.set(f"Loaded {len(self.image_list)} images from {directory}")

    def set_output_directory(self):
        directory = filedialog.askdirectory(title="Select Output Directory")
        if directory:
            self.output_dir = Path(directory)
            self.output_dir.mkdir(exist_ok=True)
            self.status_var.set(f"Output directory: {directory}")

    def on_image_select(self, event):
        selection = self.image_listbox.curselection()
        if not selection:
            return

        idx = selection[0]
        self.current_image_idx = idx
        self.current_image_path = self.image_list[idx]
        self.load_image()

    def load_image(self):
        if not self.current_image_path:
            return

        self.current_image = Image.open(self.current_image_path)
        self.annotations = []
        self.current_box = None
        self.selected_box_idx = None

        self.display_image()
        self.status_var.set(f"Loaded: {self.current_image_path.name}")

    def display_image(self):
        if not self.current_image:
            return

        canvas_width = self.canvas.winfo_width()
        canvas_height = self.canvas.winfo_height()

        if canvas_width <= 1 or canvas_height <= 1:
            self.root.after(100, self.display_image)
            return

        img_width, img_height = self.current_image.size

        scale_x = canvas_width / img_width
        scale_y = canvas_height / img_height
        self.scale_factor = min(scale_x, scale_y, 1.0)

        self.display_width = int(img_width * self.scale_factor)
        self.display_height = int(img_height * self.scale_factor)

        display_img = self.current_image.resize(
            (self.display_width, self.display_height), Image.Resampling.LANCZOS
        )
        display_img = display_img.copy()
        draw = ImageDraw.Draw(display_img)

        for i, ann in enumerate(self.annotations):
            if ann['type'] == 'box':
                x1, y1, x2, y2 = ann['coords']
                x1_s = int(x1 * self.scale_factor)
                y1_s = int(y1 * self.scale_factor)
                x2_s = int(x2 * self.scale_factor)
                y2_s = int(y2 * self.scale_factor)

                color = self.get_class_color(ann['class'])
                width = 3 if i == self.selected_box_idx else 2
                draw.rectangle([x1_s, y1_s, x2_s, y2_s], outline=color, width=width)

                if ann['class'] in self.model_names:
                    label_text = self.model_names[ann['class']]
                else:
                    label_text = f"Class {ann['class']}"
                text_bbox = draw.textbbox((0, 0), label_text)
                text_width = text_bbox[2] - text_bbox[0]
                text_height = text_bbox[3] - text_bbox[1]
                text_y = y1_s - text_height - 5
                if text_y < 0:
                    text_y = y1_s + 2
                draw.rectangle(
                    [x1_s, text_y, x1_s + text_width + 4, text_y + text_height + 4],
                    fill=color
                )
                draw.text((x1_s + 2, text_y + 2), label_text, fill='white')

                keypoints = ann.get('keypoints', [])
                for kp in keypoints:
                    kp_x, kp_y = kp['coords']
                    kp_x_s = int(kp_x * self.scale_factor)
                    kp_y_s = int(kp_y * self.scale_factor)
                    kp_color = self.get_class_color(kp['class'])
                    radius = 4

                    if kp['visible']:
                        draw.ellipse(
                            [kp_x_s - radius, kp_y_s - radius,
                             kp_x_s + radius, kp_y_s + radius],
                            fill=kp_color, outline='white', width=2
                        )
                        draw.text((kp_x_s + 6, kp_y_s - 6), f"{kp['class']}", fill=kp_color)
                    else:
                        draw.ellipse(
                            [kp_x_s - radius, kp_y_s - radius,
                             kp_x_s + radius, kp_y_s + radius],
                            outline='gray', width=2
                        )
                        draw.line([kp_x_s - radius, kp_y_s - radius,
                                   kp_x_s + radius, kp_y_s + radius], fill='gray', width=2)
                        draw.line([kp_x_s - radius, kp_y_s + radius,
                                   kp_x_s + radius, kp_y_s - radius], fill='gray', width=2)
                        draw.text((kp_x_s + 6, kp_y_s - 6), f"{kp['class']}", fill='gray')

                if i == self.selected_box_idx:
                    handle_size = 6
                    for x, y in [(x1_s, y1_s), (x2_s, y1_s), (x1_s, y2_s), (x2_s, y2_s)]:
                        draw.rectangle(
                            [x - handle_size, y - handle_size,
                             x + handle_size, y + handle_size],
                            fill=BTN_BLUE, outline='white'
                        )
                    for x, y in [
                        (x1_s, (y1_s + y2_s) // 2),
                        (x2_s, (y1_s + y2_s) // 2),
                        ((x1_s + x2_s) // 2, y1_s),
                        ((x1_s + x2_s) // 2, y2_s)
                    ]:
                        draw.rectangle(
                            [x - handle_size, y - handle_size,
                             x + handle_size, y + handle_size],
                            fill=BTN_YELLOW, outline='white'
                        )

        if self.current_box:
            canvas_width = self.canvas.winfo_width()
            canvas_height = self.canvas.winfo_height()
            x_offset = (canvas_width - self.display_width) // 2
            y_offset = (canvas_height - self.display_height) // 2

            x1, y1, x2, y2 = self.current_box
            draw.rectangle(
                [min(x1 - x_offset, x2 - x_offset),
                 min(y1 - y_offset, y2 - y_offset),
                 max(x1 - x_offset, x2 - x_offset),
                 max(y1 - y_offset, y2 - y_offset)],
                outline=ACCENT, width=2
            )

        self.current_photo = ImageTk.PhotoImage(display_img)

        canvas_width = self.canvas.winfo_width()
        canvas_height = self.canvas.winfo_height()
        x_offset = (canvas_width - self.display_width) // 2
        y_offset = (canvas_height - self.display_height) // 2

        self.canvas.delete('all')
        self.canvas.create_image(x_offset, y_offset, anchor=tk.NW,
                                 image=self.current_photo)

    def get_image_coords(self, canvas_x, canvas_y):
        canvas_width = self.canvas.winfo_width()
        canvas_height = self.canvas.winfo_height()

        x_offset = (canvas_width - self.display_width) // 2
        y_offset = (canvas_height - self.display_height) // 2

        img_x = (canvas_x - x_offset) / self.scale_factor
        img_y = (canvas_y - y_offset) / self.scale_factor

        return img_x, img_y

    def on_mouse_down(self, event):
        if not self.current_image:
            return

        img_x, img_y = self.get_image_coords(event.x, event.y)

        if (img_x < 0 or img_y < 0 or
                img_x >= self.current_image.width or
                img_y >= self.current_image.height):
            return

        mode = self.mode_var.get()

        if mode == 'box':
            if self.selected_box_idx is not None:
                handle = self.get_handle_at_position(img_x, img_y, self.selected_box_idx)
                if handle:
                    self.dragging_handle = handle
                    self.drag_start = (img_x, img_y)
                    return

            for i, ann in enumerate(self.annotations):
                if ann['type'] == 'box':
                    x1, y1, x2, y2 = ann['coords']
                    if x1 <= img_x <= x2 and y1 <= img_y <= y2:
                        if i == self.selected_box_idx:
                            self.change_box_class(i)
                            return
                        self.selected_box_idx = i
                        self.display_image()
                        return

            self.selected_box_idx = None
            self.drag_start = (event.x, event.y)
            self.current_box = [event.x, event.y, event.x, event.y]

        elif mode == 'keypoint':
            clicked_box = False
            for i, ann in enumerate(self.annotations):
                if ann['type'] == 'box':
                    x1, y1, x2, y2 = ann['coords']
                    if x1 <= img_x <= x2 and y1 <= img_y <= y2:
                        keypoints = ann.get('keypoints', [])
                        clicked_kp = False
                        for idx, kp in enumerate(keypoints):
                            kp_x, kp_y = kp['coords']
                            distance = ((img_x - kp_x) ** 2 + (img_y - kp_y) ** 2) ** 0.5
                            if distance < 10 / self.scale_factor:
                                keypoints[idx]['visible'] = 0 if keypoints[idx]['visible'] else 1
                                self.selected_box_idx = i
                                self.display_image()
                                self.status_var.set(
                                    f"Toggled keypoint {keypoints[idx]['class']} visibility"
                                )
                                clicked_kp = True
                                break

                        if not clicked_kp:
                            if self.selected_box_idx == i:
                                if event.state & 0x0004:
                                    self.change_box_class(i)
                                else:
                                    try:
                                        class_id = int(self.class_var.get())
                                        if 'keypoints' not in ann:
                                            ann['keypoints'] = []
                                        ann['keypoints'].append({
                                            'class': class_id,
                                            'coords': (img_x, img_y),
                                            'visible': 1
                                        })
                                        self.display_image()
                                        self.status_var.set(
                                            f"Added keypoint class {class_id} at "
                                            f"({int(img_x)}, {int(img_y)})"
                                        )
                                    except ValueError:
                                        messagebox.showerror("Error", "Invalid class ID")
                            else:
                                self.selected_box_idx = i
                                self.display_image()
                                self.status_var.set(
                                    f"Selected box {i} (class {ann['class']}). "
                                    "Click inside to add keypoints, Ctrl+click to change class."
                                )
                        clicked_box = True
                        break

            if not clicked_box:
                self.selected_box_idx = None
                self.drag_start = (event.x, event.y)
                self.current_box = [event.x, event.y, event.x, event.y]
                self.status_var.set("Drawing new box...")

    def get_handle_at_position(self, img_x, img_y, box_idx):
        if box_idx >= len(self.annotations):
            return None

        ann = self.annotations[box_idx]
        if ann['type'] != 'box':
            return None

        x1, y1, x2, y2 = ann['coords']
        threshold = 10 / self.scale_factor

        if abs(img_x - x1) < threshold and abs(img_y - y1) < threshold:
            return 'tl'
        if abs(img_x - x2) < threshold and abs(img_y - y1) < threshold:
            return 'tr'
        if abs(img_x - x1) < threshold and abs(img_y - y2) < threshold:
            return 'bl'
        if abs(img_x - x2) < threshold and abs(img_y - y2) < threshold:
            return 'br'

        if abs(img_x - x1) < threshold and y1 <= img_y <= y2:
            return 'l'
        if abs(img_x - x2) < threshold and y1 <= img_y <= y2:
            return 'r'
        if abs(img_y - y1) < threshold and x1 <= img_x <= x2:
            return 't'
        if abs(img_y - y2) < threshold and x1 <= img_x <= x2:
            return 'b'

        return None

    def on_mouse_drag(self, event):
        if not self.current_image:
            return

        mode = self.mode_var.get()

        if mode == 'box':
            if self.dragging_handle and self.selected_box_idx is not None:
                img_x, img_y = self.get_image_coords(event.x, event.y)
                ann = self.annotations[self.selected_box_idx]
                x1, y1, x2, y2 = ann['coords']

                handle = self.dragging_handle
                if handle == 'tl':
                    x1, y1 = img_x, img_y
                elif handle == 'tr':
                    x2, y1 = img_x, img_y
                elif handle == 'bl':
                    x1, y2 = img_x, img_y
                elif handle == 'br':
                    x2, y2 = img_x, img_y
                elif handle == 'l':
                    x1 = img_x
                elif handle == 'r':
                    x2 = img_x
                elif handle == 't':
                    y1 = img_y
                elif handle == 'b':
                    y2 = img_y

                if x1 > x2:
                    x1, x2 = x2, x1
                if y1 > y2:
                    y1, y2 = y2, y1

                ann['coords'] = [x1, y1, x2, y2]
                self.display_image()

            elif self.current_box:
                self.current_box[2] = event.x
                self.current_box[3] = event.y
                self.display_image()

        elif mode == 'keypoint':
            if self.current_box:
                self.current_box[2] = event.x
                self.current_box[3] = event.y
                self.display_image()

    def on_mouse_up(self, event):
        if not self.current_image:
            return

        mode = self.mode_var.get()

        if mode == 'box':
            if self.dragging_handle:
                self.dragging_handle = None
                self.drag_start = None

            elif self.current_box:
                x1_c, y1_c, x2_c, y2_c = self.current_box

                x1, y1 = self.get_image_coords(x1_c, y1_c)
                x2, y2 = self.get_image_coords(x2_c, y2_c)

                if x1 > x2:
                    x1, x2 = x2, x1
                if y1 > y2:
                    y1, y2 = y2, y1

                if abs(x2 - x1) > 5 and abs(y2 - y1) > 5:
                    try:
                        class_id = int(self.class_var.get())
                        self.annotations.append({
                            'type': 'box',
                            'class': class_id,
                            'coords': [x1, y1, x2, y2],
                            'keypoints': []
                        })
                        self.status_var.set(f"Added box: class {class_id}")
                    except ValueError:
                        messagebox.showerror("Error", "Invalid class ID")

                self.current_box = None
                self.display_image()

        elif mode == 'keypoint':
            if self.current_box:
                x1_c, y1_c, x2_c, y2_c = self.current_box

                x1, y1 = self.get_image_coords(x1_c, y1_c)
                x2, y2 = self.get_image_coords(x2_c, y2_c)

                if x1 > x2:
                    x1, x2 = x2, x1
                if y1 > y2:
                    y1, y2 = y2, y1

                if abs(x2 - x1) > 5 and abs(y2 - y1) > 5:
                    try:
                        class_id = int(self.class_var.get())
                        self.annotations.append({
                            'type': 'box',
                            'class': class_id,
                            'coords': [x1, y1, x2, y2],
                            'keypoints': []
                        })
                        self.selected_box_idx = len(self.annotations) - 1
                        self.status_var.set(
                            f"Added box: class {class_id}. Click inside to add keypoints."
                        )
                    except ValueError:
                        messagebox.showerror("Error", "Invalid class ID")

                self.current_box = None
                self.display_image()

    def on_mouse_move(self, event):
        if not self.current_image or self.mode_var.get() != 'box':
            return

        if (self.selected_box_idx is not None and
                not self.dragging_handle and not self.current_box):
            img_x, img_y = self.get_image_coords(event.x, event.y)
            handle = self.get_handle_at_position(img_x, img_y, self.selected_box_idx)

            if handle in ['tl', 'br']:
                self.canvas.config(cursor='top_left_corner')
            elif handle in ['tr', 'bl']:
                self.canvas.config(cursor='top_right_corner')
            elif handle in ['l', 'r']:
                self.canvas.config(cursor='sb_h_double_arrow')
            elif handle in ['t', 'b']:
                self.canvas.config(cursor='sb_v_double_arrow')
            else:
                self.canvas.config(cursor='cross')
        else:
            self.canvas.config(cursor='cross')

    def on_mode_change(self, event):
        mode = self.mode_var.get()
        if mode == 'box':
            self.status_var.set(
                "Box mode: Drag to draw boxes. Click on box to select and resize."
            )
        elif mode == 'keypoint':
            self.status_var.set(
                "Keypoint mode: Drag to draw box, click box to select, "
                "click inside to add keypoints. Click keypoint to toggle visibility."
            )
        self.selected_box_idx = None
        self.display_image()

    def clear_annotations(self):
        if messagebox.askyesno("Confirm", "Clear all annotations?"):
            self.annotations = []
            self.selected_box_idx = None
            self.display_image()
            self.status_var.set("Annotations cleared")

    def delete_selected(self):
        if (self.selected_box_idx is not None and
                self.selected_box_idx < len(self.annotations)):
            self.annotations.pop(self.selected_box_idx)
            self.selected_box_idx = None
            self.display_image()
            self.status_var.set("Deleted selected annotation")
        else:
            self.status_var.set("No annotation selected")

    def clear_box_keypoints(self):
        if (self.selected_box_idx is not None and
                self.selected_box_idx < len(self.annotations)):
            ann = self.annotations[self.selected_box_idx]
            if ann['type'] == 'box':
                ann['keypoints'] = []
                self.display_image()
                self.status_var.set("Cleared keypoints from selected box")
            else:
                self.status_var.set("Selected annotation is not a box")
        else:
            self.status_var.set("No box selected")

    def load_model(self):
        file_path = filedialog.askopenfilename(
            title="Select YOLO Model",
            filetypes=[("Model files", "*.pt *.pth"), ("All files", "*.*")]
        )
        if file_path:
            try:
                self.model = YOLO(file_path)
                self.model_path = file_path
                if hasattr(self.model, 'names'):
                    self.model_names = self.model.names
                self.status_var.set(f"Model loaded: {Path(file_path).name}")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load model: {str(e)}")
                self.model = None
                self.model_path = None
                self.model_names = {}

    def run_inference(self):
        if not self.current_image_path:
            messagebox.showerror("Error", "No image loaded")
            return

        if not self.model:
            messagebox.showerror("Error", "No model loaded. Please load a model first.")
            return

        try:
            results = self.model(
                str(self.current_image_path),
                conf=self.inference_params['conf'],
                iou=self.inference_params['iou'],
                save=self.inference_params['save'],
                verbose=False
            )[0]

            if hasattr(self.model, 'names') and not self.model_names:
                self.model_names = self.model.names

            boxes = results.boxes

            if len(boxes) == 0:
                self.status_var.set("No objects detected")
                return

            has_keypoints = (
                hasattr(results, 'keypoints') and results.keypoints is not None
            )

            for idx, box in enumerate(boxes):
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                class_id = int(box.cls[0].cpu().numpy())

                box_ann = {
                    'type': 'box',
                    'class': class_id,
                    'coords': [float(x1), float(y1), float(x2), float(y2)],
                    'keypoints': []
                }

                if has_keypoints:
                    kp_data = results.keypoints.data[idx].cpu().numpy()
                    for kp_class, kp_point in enumerate(kp_data):
                        kp_x, kp_y, kp_conf = kp_point
                        visible = 1 if kp_conf > 0.5 else 0
                        if visible:
                            box_ann['keypoints'].append({
                                'class': kp_class,
                                'coords': (float(kp_x), float(kp_y)),
                                'visible': visible
                            })

                self.annotations.append(box_ann)

            self.display_image()
            if has_keypoints:
                self.status_var.set(f"Detected {len(boxes)} objects with keypoints")
            else:
                self.status_var.set(f"Detected {len(boxes)} objects")

        except Exception as e:
            messagebox.showerror("Error", f"Inference failed: {str(e)}")

    def open_inference_settings(self):
        sw = tk.Toplevel(self.root)
        sw.title("Inference Settings")
        sw.geometry("320x250")
        sw.configure(bg=BG_DARK)
        sw.transient(self.root)
        sw.grab_set()

        def row(parent, label_text):
            f = tk.Frame(parent, bg=BG_DARK, padx=12, pady=6)
            f.pack(fill=tk.X)
            tk.Label(f, text=label_text, bg=BG_DARK, fg=TEXT_PRIMARY,
                     font=self.font_normal).pack(side=tk.LEFT)
            return f

        conf_frame = row(sw, "Confidence Threshold:")
        conf_var = tk.StringVar(value=str(self.inference_params['conf']))
        tk.Entry(conf_frame, textvariable=conf_var, width=10,
                 bg=BG_CARD, fg=TEXT_PRIMARY, insertbackground=ACCENT,
                 relief=tk.FLAT, bd=4).pack(side=tk.RIGHT)

        iou_frame = row(sw, "IOU Threshold:")
        iou_var = tk.StringVar(value=str(self.inference_params['iou']))
        tk.Entry(iou_frame, textvariable=iou_var, width=10,
                 bg=BG_CARD, fg=TEXT_PRIMARY, insertbackground=ACCENT,
                 relief=tk.FLAT, bd=4).pack(side=tk.RIGHT)

        show_frame = row(sw, "Show Results:")
        show_var = tk.BooleanVar(value=self.inference_params['show'])
        tk.Checkbutton(show_frame, variable=show_var,
                       bg=BG_DARK, fg=TEXT_PRIMARY,
                       selectcolor=BG_CARD, activebackground=BG_DARK).pack(side=tk.RIGHT)

        save_frame = row(sw, "Save Results:")
        save_var = tk.BooleanVar(value=self.inference_params['save'])
        tk.Checkbutton(save_frame, variable=save_var,
                       bg=BG_DARK, fg=TEXT_PRIMARY,
                       selectcolor=BG_CARD, activebackground=BG_DARK).pack(side=tk.RIGHT)

        btn_frame = tk.Frame(sw, bg=BG_DARK, padx=12, pady=12)
        btn_frame.pack(fill=tk.X)

        def save_settings():
            try:
                conf = float(conf_var.get())
                iou = float(iou_var.get())
                if not (0 <= conf <= 1):
                    messagebox.showerror("Error", "Confidence must be between 0 and 1")
                    return
                if not (0 <= iou <= 1):
                    messagebox.showerror("Error", "IOU must be between 0 and 1")
                    return
                self.inference_params['conf'] = conf
                self.inference_params['iou'] = iou
                self.inference_params['show'] = show_var.get()
                self.inference_params['save'] = save_var.get()
                self.status_var.set("Inference settings updated")
                sw.destroy()
            except ValueError:
                messagebox.showerror("Error", "Invalid confidence or IOU value")

        self.make_button(btn_frame, "Save", save_settings, bg=BTN_GREEN,
                         width=10).pack(side=tk.LEFT, padx=5)
        self.make_button(btn_frame, "Cancel", sw.destroy, bg=BTN_RED,
                         width=10).pack(side=tk.RIGHT, padx=5)

    def change_box_class(self, box_idx):
        if box_idx >= len(self.annotations):
            return

        ann = self.annotations[box_idx]
        if ann['type'] != 'box':
            return

        current_class = ann['class']

        dialog = tk.Toplevel(self.root)
        dialog.title("Change Box Class")
        dialog.geometry("360x170")
        dialog.configure(bg=BG_DARK)
        dialog.transient(self.root)

        dialog.update_idletasks()
        x = (dialog.winfo_screenwidth() // 2) - (dialog.winfo_width() // 2)
        y = (dialog.winfo_screenheight() // 2) - (dialog.winfo_height() // 2)
        dialog.geometry(f"+{x}+{y}")
        dialog.grab_set()

        label_text = f"Current class: {current_class}"
        if current_class in self.model_names:
            label_text += f" ({self.model_names[current_class]})"
        tk.Label(dialog, text=label_text,
                 bg=BG_DARK, fg=TEXT_PRIMARY,
                 font=self.font_large).pack(pady=10)

        tk.Label(dialog, text="Enter any class number (0, 1, 2, ...)",
                 bg=BG_DARK, fg=TEXT_MUTED,
                 font=self.font_italic).pack(pady=(0, 5))

        entry_frame = tk.Frame(dialog, bg=BG_DARK)
        entry_frame.pack(pady=5)
        tk.Label(entry_frame, text="New class number:",
                 bg=BG_DARK, fg=TEXT_PRIMARY,
                 font=self.font_normal).pack(side=tk.LEFT, padx=5)
        class_entry = tk.Entry(entry_frame, width=10,
                               bg=BG_CARD, fg=TEXT_PRIMARY,
                               insertbackground=ACCENT, relief=tk.FLAT, bd=4)
        class_entry.pack(side=tk.LEFT, padx=5)
        class_entry.focus_set()

        button_frame = tk.Frame(dialog, bg=BG_DARK)
        button_frame.pack(pady=10)

        def apply_change():
            try:
                new_class = int(class_entry.get())
                if new_class < 0:
                    messagebox.showerror("Error", "Class must be non-negative", parent=dialog)
                    return
                ann['class'] = new_class
                self.display_image()
                self.status_var.set(f"Changed box class to {new_class}")
                dialog.destroy()
            except ValueError:
                messagebox.showerror("Error", "Invalid class number", parent=dialog)

        class_entry.bind('<Return>', lambda e: apply_change())
        class_entry.bind('<Escape>', lambda e: dialog.destroy())

        self.make_button(button_frame, "Apply", apply_change,
                         bg=BTN_GREEN, width=10).pack(side=tk.LEFT, padx=5)
        self.make_button(button_frame, "Cancel", dialog.destroy,
                         bg=BTN_RED, width=10).pack(side=tk.LEFT, padx=5)

    def save_and_next(self):
        if not self.current_image_path or not self.output_dir:
            messagebox.showerror("Error", "No image loaded or output directory not set")
            return

        if not self.annotations:
            if not messagebox.askyesno("Warning", "No annotations. Save anyway?"):
                return

        images_dir = self.output_dir / "images"
        labels_dir = self.output_dir / "labels"
        images_dir.mkdir(exist_ok=True)
        labels_dir.mkdir(exist_ok=True)

        self.key_counter += 1
        keynum = self.key_counter

        original_name = self.current_image_path.stem

        img_filename = f"{original_name}_{keynum}{self.current_image_path.suffix}"
        label_filename = f"{original_name}_{keynum}.txt"

        img_output_path = images_dir / img_filename
        self.current_image.save(img_output_path)

        label_output_path = labels_dir / label_filename
        img_width, img_height = self.current_image.size

        try:
            num_kp_classes = int(self.num_kp_classes_var.get())
        except ValueError:
            num_kp_classes = 0

        with open(label_output_path, 'w') as f:
            for ann in self.annotations:
                if ann['type'] == 'box':
                    x1, y1, x2, y2 = ann['coords']
                    x_center = ((x1 + x2) / 2) / img_width
                    y_center = ((y1 + y2) / 2) / img_height
                    width = (x2 - x1) / img_width
                    height = (y2 - y1) / img_height

                    line = (f"{ann['class']} {x_center:.6f} {y_center:.6f} "
                            f"{width:.6f} {height:.6f}")

                    kp_array = {}
                    for kp in ann.get('keypoints', []):
                        kp_array[kp['class']] = kp

                    for kp_class in range(num_kp_classes):
                        if kp_class in kp_array:
                            kp = kp_array[kp_class]
                            x_norm = kp['coords'][0] / img_width
                            y_norm = kp['coords'][1] / img_height
                            visible = kp['visible']
                            line += f" {x_norm:.6f} {y_norm:.6f} {visible}"
                        else:
                            line += " 0.000000 0.000000 0"

                    f.write(line + "\n")

        self.save_key_counter()
        self.status_var.set(f"Saved: {img_filename} and {label_filename}")

        if self.current_image_idx is not None:
            next_idx = self.current_image_idx + 1
            if next_idx < len(self.image_list):
                self.image_listbox.selection_clear(0, tk.END)
                self.image_listbox.selection_set(next_idx)
                self.image_listbox.see(next_idx)
                self.current_image_idx = next_idx
                self.current_image_path = self.image_list[next_idx]
                self.load_image()
            else:
                messagebox.showinfo("Done", "All images labeled!")


def main():
    root = tk.Tk()
    app = YOLOLabelTool(root)
    root.mainloop()


if __name__ == '__main__':
    main()

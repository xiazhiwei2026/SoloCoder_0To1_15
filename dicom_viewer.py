import tkinter as tk
from tkinter import filedialog, messagebox
import pydicom
import numpy as np
from PIL import Image, ImageTk, ImageDraw, ImageFont


class DicomImage:
    def __init__(self):
        self.raw_data = None
        self.image_array = None
        self.original_window_center = None
        self.original_window_width = None
        self.current_window_center = None
        self.current_window_width = None
        self.min_value = None
        self.max_value = None
        self.rows = 0
        self.cols = 0

    def load(self, file_path):
        try:
            ds = pydicom.dcmread(file_path)
            self.raw_data = ds.pixel_array
            
            if hasattr(ds, 'RescaleSlope') and hasattr(ds, 'RescaleIntercept'):
                self.image_array = (self.raw_data * ds.RescaleSlope) + ds.RescaleIntercept
            else:
                self.image_array = self.raw_data.astype(np.float32)
            
            self.rows, self.cols = self.image_array.shape
            self.min_value = np.min(self.image_array)
            self.max_value = np.max(self.image_array)
            
            if hasattr(ds, 'WindowCenter') and hasattr(ds, 'WindowWidth'):
                wc = ds.WindowCenter
                ww = ds.WindowWidth
                if isinstance(wc, list):
                    wc = wc[0]
                if isinstance(ww, list):
                    ww = ww[0]
                self.original_window_center = float(wc)
                self.original_window_width = float(ww)
            else:
                self.original_window_center = (self.min_value + self.max_value) / 2.0
                self.original_window_width = self.max_value - self.min_value
            
            self.current_window_center = self.original_window_center
            self.current_window_width = self.original_window_width
            
            return True
        except Exception as e:
            print(f"Error loading DICOM: {e}")
            return False

    def apply_window(self, center=None, width=None):
        if center is not None:
            self.current_window_center = center
        if width is not None:
            self.current_window_width = max(1, width)
        
        c = self.current_window_center
        w = self.current_window_width
        
        low = c - w / 2.0
        high = c + w / 2.0
        
        windowed = np.clip((self.image_array - low) / (high - low) * 255, 0, 255)
        return windowed.astype(np.uint8)

    def reset_window(self):
        self.current_window_center = self.original_window_center
        self.current_window_width = self.original_window_width

    def get_pixel_value(self, x, y):
        if 0 <= y < self.rows and 0 <= x < self.cols:
            return self.image_array[y, x]
        return None


class ImagePanel:
    def __init__(self, parent, panel_name):
        self.parent = parent
        self.panel_name = panel_name
        self.dicom_image = DicomImage()
        self.original_dicom = None
        self.display_image = None
        self.photo_image = None
        self.is_dragging = False
        self.is_panning = False
        self.last_x = 0
        self.last_y = 0
        self.scale_factor = 1.0
        self.offset_x = 0
        self.offset_y = 0
        self.is_temp_displaying = False
        self.saved_dicom = None
        
        self.zoom_level = 1.0
        self.pan_offset_x = 0.0
        self.pan_offset_y = 0.0
        self.base_scale_factor = 1.0
        
        self.on_zoom_callback = None
        self.on_pan_callback = None
        self.sibling_panel = None
        
        self._create_widgets()
        self._bind_events()

    def _create_widgets(self):
        self.frame = tk.Frame(self.parent, bg='#2b2b2b', bd=2, relief=tk.SUNKEN)
        self.frame.pack(side=tk.LEFT, padx=10, pady=10, fill=tk.BOTH, expand=True)
        
        self.title_label = tk.Label(self.frame, text=self.panel_name, bg='#2b2b2b', fg='white', font=('Arial', 12, 'bold'))
        self.title_label.pack(side=tk.TOP, pady=5)
        
        self.canvas = tk.Canvas(self.frame, bg='black', highlightthickness=0, cursor='cross')
        self.canvas.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.info_frame = tk.Frame(self.frame, bg='#2b2b2b')
        self.info_frame.pack(side=tk.TOP, fill=tk.X, padx=5)
        
        self.window_info_label = tk.Label(self.info_frame, text='窗宽: -- | 窗位: --', bg='#2b2b2b', fg='lightgray', font=('Consolas', 10))
        self.window_info_label.pack(side=tk.LEFT)
        
        self.pixel_value_label = tk.Label(self.info_frame, text='像素值: --', bg='#2b2b2b', fg='yellow', font=('Consolas', 10))
        self.pixel_value_label.pack(side=tk.RIGHT)
        
        self.button_frame = tk.Frame(self.frame, bg='#2b2b2b')
        self.button_frame.pack(side=tk.TOP, fill=tk.X, padx=5, pady=5)
        
        self.load_button = tk.Button(self.button_frame, text='加载图像', command=self.load_dicom, bg='#4a4a4a', fg='white', relief=tk.FLAT)
        self.load_button.pack(side=tk.LEFT, padx=5)
        
        self.reset_button = tk.Button(self.button_frame, text='重置窗宽窗位', command=self.reset_window, bg='#4a4a4a', fg='white', relief=tk.FLAT)
        self.reset_button.pack(side=tk.LEFT, padx=5)
        
        self.reset_view_button = tk.Button(self.button_frame, text='重置视图', command=self.reset_view, bg='#4a4a4a', fg='white', relief=tk.FLAT)
        self.reset_view_button.pack(side=tk.LEFT, padx=5)

    def _bind_events(self):
        self.canvas.bind('<Button-1>', self._on_mouse_down)
        self.canvas.bind('<B1-Motion>', self._on_mouse_drag)
        self.canvas.bind('<ButtonRelease-1>', self._on_mouse_up)
        self.canvas.bind('<Motion>', self._on_mouse_move)
        self.canvas.bind('<Leave>', self._on_mouse_leave)
        self.canvas.bind('<Configure>', self._on_resize)
        self.canvas.bind('<MouseWheel>', self._on_mouse_wheel)

    def _on_mouse_down(self, event):
        if self.dicom_image.image_array is None:
            return
        
        state = event.state
        ctrl_pressed = (state & 0x4) != 0
        
        if ctrl_pressed:
            self.is_panning = True
            self.is_dragging = False
            self.canvas.config(cursor='hand1')
        else:
            self.is_dragging = True
            self.is_panning = False
            self.canvas.config(cursor='fleur')
        
        self.last_x = event.x
        self.last_y = event.y

    def _on_mouse_drag(self, event):
        if self.dicom_image.image_array is None:
            return
        
        if self.is_panning:
            dx = event.x - self.last_x
            dy = event.y - self.last_y
            
            self.last_x = event.x
            self.last_y = event.y
            
            self.pan_offset_x += dx
            self.pan_offset_y += dy
            
            self._clamp_pan_offset()
            
            if self.on_pan_callback:
                self.on_pan_callback(dx, dy, self)
            elif self.sibling_panel and not self.sibling_panel.is_panning:
                self.sibling_panel.set_pan_offset(self.pan_offset_x, self.pan_offset_y)
            
            self._update_display()
            
        elif self.is_dragging:
            dx = event.x - self.last_x
            dy = event.y - self.last_y
            
            self.last_x = event.x
            self.last_y = event.y
            
            wc_factor = 5.0
            ww_factor = 10.0
            
            new_center = self.dicom_image.current_window_center + (dy * wc_factor)
            new_width = self.dicom_image.current_window_width + (dx * ww_factor)
            
            new_width = max(1, new_width)
            
            self.dicom_image.current_window_center = new_center
            self.dicom_image.current_window_width = new_width
            
            self._update_display()
            self._update_window_info()

    def _on_mouse_up(self, event):
        self.is_dragging = False
        self.is_panning = False
        self.canvas.config(cursor='cross')

    def _on_mouse_wheel(self, event):
        if self.dicom_image.image_array is None:
            return
        
        delta = event.delta
        zoom_factor = 1.1
        
        if delta > 0:
            new_zoom = self.zoom_level * zoom_factor
        else:
            new_zoom = self.zoom_level / zoom_factor
        
        new_zoom = max(0.1, min(10.0, new_zoom))
        
        if new_zoom != self.zoom_level:
            self.zoom_level = new_zoom
            
            if self.on_zoom_callback:
                self.on_zoom_callback(self.zoom_level, self)
            elif self.sibling_panel:
                self.sibling_panel.set_zoom_level(self.zoom_level)
            
            self._update_display()

    def _on_mouse_move(self, event):
        if self.dicom_image.image_array is None:
            return
        
        canvas_width = self.canvas.winfo_width()
        canvas_height = self.canvas.winfo_height()
        
        effective_scale = self.base_scale_factor * self.zoom_level
        
        display_width = self.cols * effective_scale
        display_height = self.rows * effective_scale
        
        center_x = canvas_width / 2 + self.pan_offset_x
        center_y = canvas_height / 2 + self.pan_offset_y
        
        img_left = center_x - display_width / 2
        img_top = center_y - display_height / 2
        
        img_x = int((event.x - img_left) / effective_scale)
        img_y = int((event.y - img_top) / effective_scale)
        
        pixel_value = self.dicom_image.get_pixel_value(img_x, img_y)
        if pixel_value is not None:
            self.pixel_value_label.config(text=f'像素值: {pixel_value:.0f}')
        else:
            self.pixel_value_label.config(text='像素值: --')

    def _on_mouse_leave(self, event):
        self.pixel_value_label.config(text='像素值: --')

    def _on_resize(self, event):
        if self.dicom_image.image_array is not None:
            self._update_display()

    def _update_display(self):
        if self.dicom_image.image_array is None:
            return
        
        windowed = self.dicom_image.apply_window()
        
        pil_image = Image.fromarray(windowed)
        
        canvas_width = self.canvas.winfo_width()
        canvas_height = self.canvas.winfo_height()
        
        if canvas_width <= 1 or canvas_height <= 1:
            return
        
        img_ratio = self.rows / self.cols
        canvas_ratio = canvas_height / canvas_width
        
        if img_ratio > canvas_ratio:
            base_display_height = canvas_height - 20
            base_display_width = int(base_display_height / img_ratio)
        else:
            base_display_width = canvas_width - 20
            base_display_height = int(base_display_width * img_ratio)
        
        self.base_scale_factor = base_display_width / self.cols
        
        effective_scale = self.base_scale_factor * self.zoom_level
        
        display_width = int(self.cols * effective_scale)
        display_height = int(self.rows * effective_scale)
        
        pil_image = pil_image.resize((display_width, display_height), Image.Resampling.LANCZOS)
        
        self.scale_factor = effective_scale
        
        self.display_image = pil_image
        self.photo_image = ImageTk.PhotoImage(pil_image)
        
        self.canvas.delete('all')
        
        center_x = canvas_width / 2 + self.pan_offset_x
        center_y = canvas_height / 2 + self.pan_offset_y
        
        x = int(center_x - display_width / 2)
        y = int(center_y - display_height / 2)
        
        self.offset_x = x
        self.offset_y = y
        
        self.canvas.create_image(x, y, anchor=tk.NW, image=self.photo_image)

    def _update_window_info(self):
        if self.dicom_image.image_array is None:
            return
        wc = self.dicom_image.current_window_center
        ww = self.dicom_image.current_window_width
        self.window_info_label.config(text=f'窗宽: {ww:.0f} | 窗位: {wc:.0f}')

    def load_dicom(self, file_path=None):
        if file_path is None:
            file_path = filedialog.askopenfilename(
                title='选择DICOM文件',
                filetypes=[('DICOM文件', '*.dcm'), ('所有文件', '*.*')]
            )
        
        if not file_path:
            return False
        
        if self.dicom_image.load(file_path):
            self.cols = self.dicom_image.cols
            self.rows = self.dicom_image.rows
            self.original_dicom = DicomImage()
            self.original_dicom.raw_data = self.dicom_image.raw_data.copy()
            self.original_dicom.image_array = self.dicom_image.image_array.copy()
            self.original_dicom.original_window_center = self.dicom_image.original_window_center
            self.original_dicom.original_window_width = self.dicom_image.original_window_width
            self.original_dicom.current_window_center = self.dicom_image.current_window_center
            self.original_dicom.current_window_width = self.dicom_image.current_window_width
            self.original_dicom.min_value = self.dicom_image.min_value
            self.original_dicom.max_value = self.dicom_image.max_value
            self.original_dicom.rows = self.dicom_image.rows
            self.original_dicom.cols = self.dicom_image.cols
            
            self.zoom_level = 1.0
            self.pan_offset_x = 0.0
            self.pan_offset_y = 0.0
            
            self._update_display()
            self._update_window_info()
            return True
        else:
            messagebox.showerror('错误', '无法加载DICOM文件')
            return False

    def reset_window(self):
        if self.dicom_image.image_array is None:
            return
        self.dicom_image.reset_window()
        self._update_display()
        self._update_window_info()

    def reset_view(self):
        if self.dicom_image.image_array is None:
            return
        
        self.zoom_level = 1.0
        self.pan_offset_x = 0.0
        self.pan_offset_y = 0.0
        
        if self.sibling_panel:
            self.sibling_panel.zoom_level = 1.0
            self.sibling_panel.pan_offset_x = 0.0
            self.sibling_panel.pan_offset_y = 0.0
            self.sibling_panel._update_display()
        
        self._update_display()

    def set_zoom_level(self, zoom_level):
        if self.dicom_image.image_array is None:
            return
        self.zoom_level = max(0.1, min(10.0, zoom_level))
        self._clamp_pan_offset()
        self._update_display()

    def _clamp_pan_offset(self):
        if self.dicom_image.image_array is None:
            return
        
        canvas_width = self.canvas.winfo_width()
        canvas_height = self.canvas.winfo_height()
        
        if canvas_width <= 1 or canvas_height <= 1:
            return
        
        effective_scale = self.base_scale_factor * self.zoom_level
        
        display_width = self.cols * effective_scale
        display_height = self.rows * effective_scale
        
        if display_width <= canvas_width:
            min_offset_x = -(canvas_width - display_width) / 2.0
            max_offset_x = (canvas_width - display_width) / 2.0
        else:
            min_offset_x = -(display_width - canvas_width) / 2.0
            max_offset_x = (display_width - canvas_width) / 2.0
        
        if display_height <= canvas_height:
            min_offset_y = -(canvas_height - display_height) / 2.0
            max_offset_y = (canvas_height - display_height) / 2.0
        else:
            min_offset_y = -(display_height - canvas_height) / 2.0
            max_offset_y = (display_height - canvas_height) / 2.0
        
        self.pan_offset_x = max(min_offset_x, min(max_offset_x, self.pan_offset_x))
        self.pan_offset_y = max(min_offset_y, min(max_offset_y, self.pan_offset_y))

    def set_pan_offset(self, pan_x, pan_y):
        if self.dicom_image.image_array is None:
            return
        self.pan_offset_x = pan_x
        self.pan_offset_y = pan_y
        self._clamp_pan_offset()
        self._update_display()

    def copy_from(self, other_panel):
        if other_panel.dicom_image.image_array is None:
            return
        
        self.dicom_image.raw_data = other_panel.dicom_image.raw_data.copy()
        self.dicom_image.image_array = other_panel.dicom_image.image_array.copy()
        self.dicom_image.original_window_center = other_panel.dicom_image.original_window_center
        self.dicom_image.original_window_width = other_panel.dicom_image.original_window_width
        self.dicom_image.current_window_center = other_panel.dicom_image.current_window_center
        self.dicom_image.current_window_width = other_panel.dicom_image.current_window_width
        self.dicom_image.min_value = other_panel.dicom_image.min_value
        self.dicom_image.max_value = other_panel.dicom_image.max_value
        self.dicom_image.rows = other_panel.dicom_image.rows
        self.dicom_image.cols = other_panel.dicom_image.cols
        
        self.cols = other_panel.cols
        self.rows = other_panel.rows
        
        self.original_dicom = DicomImage()
        self.original_dicom.raw_data = other_panel.original_dicom.raw_data.copy()
        self.original_dicom.image_array = other_panel.original_dicom.image_array.copy()
        self.original_dicom.original_window_center = other_panel.original_dicom.original_window_center
        self.original_dicom.original_window_width = other_panel.original_dicom.original_window_width
        self.original_dicom.current_window_center = other_panel.original_dicom.current_window_center
        self.original_dicom.current_window_width = other_panel.original_dicom.current_window_width
        self.original_dicom.min_value = other_panel.original_dicom.min_value
        self.original_dicom.max_value = other_panel.original_dicom.max_value
        self.original_dicom.rows = other_panel.original_dicom.rows
        self.original_dicom.cols = other_panel.original_dicom.cols
        
        self._update_display()
        self._update_window_info()

    def temp_display_from(self, other_panel):
        if other_panel.dicom_image.image_array is None:
            return False
        if self.dicom_image.image_array is None:
            return False
        if self.is_temp_displaying:
            return False
        
        self.saved_dicom = {
            'raw_data': self.dicom_image.raw_data.copy(),
            'image_array': self.dicom_image.image_array.copy(),
            'original_window_center': self.dicom_image.original_window_center,
            'original_window_width': self.dicom_image.original_window_width,
            'current_window_center': self.dicom_image.current_window_center,
            'current_window_width': self.dicom_image.current_window_width,
            'min_value': self.dicom_image.min_value,
            'max_value': self.dicom_image.max_value,
            'rows': self.dicom_image.rows,
            'cols': self.dicom_image.cols,
            'panel_rows': self.rows,
            'panel_cols': self.cols
        }
        
        self.dicom_image.raw_data = other_panel.dicom_image.raw_data.copy()
        self.dicom_image.image_array = other_panel.dicom_image.image_array.copy()
        self.dicom_image.original_window_center = other_panel.dicom_image.original_window_center
        self.dicom_image.original_window_width = other_panel.dicom_image.original_window_width
        self.dicom_image.current_window_center = other_panel.dicom_image.current_window_center
        self.dicom_image.current_window_width = other_panel.dicom_image.current_window_width
        self.dicom_image.min_value = other_panel.dicom_image.min_value
        self.dicom_image.max_value = other_panel.dicom_image.max_value
        self.dicom_image.rows = other_panel.dicom_image.rows
        self.dicom_image.cols = other_panel.dicom_image.cols
        
        self.rows = other_panel.rows
        self.cols = other_panel.cols
        
        self.is_temp_displaying = True
        self._update_display()
        self._update_window_info()
        return True

    def restore_original_display(self):
        if not self.is_temp_displaying or self.saved_dicom is None:
            return
        
        self.dicom_image.raw_data = self.saved_dicom['raw_data']
        self.dicom_image.image_array = self.saved_dicom['image_array']
        self.dicom_image.original_window_center = self.saved_dicom['original_window_center']
        self.dicom_image.original_window_width = self.saved_dicom['original_window_width']
        self.dicom_image.current_window_center = self.saved_dicom['current_window_center']
        self.dicom_image.current_window_width = self.saved_dicom['current_window_width']
        self.dicom_image.min_value = self.saved_dicom['min_value']
        self.dicom_image.max_value = self.saved_dicom['max_value']
        self.dicom_image.rows = self.saved_dicom['rows']
        self.dicom_image.cols = self.saved_dicom['cols']
        
        self.rows = self.saved_dicom['panel_rows']
        self.cols = self.saved_dicom['panel_cols']
        
        self.is_temp_displaying = False
        self.saved_dicom = None
        self._update_display()
        self._update_window_info()


class DicomViewer:
    def __init__(self, root):
        self.root = root
        self.root.title('DICOM医学影像查看器')
        self.root.geometry('1600x900')
        self.root.configure(bg='#1e1e1e')
        
        self._create_menu()
        self._create_main_layout()
        
    def _create_menu(self):
        menubar = tk.Menu(self.root)
        self.root.config(menu=menubar)
        
        file_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label='文件', menu=file_menu)
        file_menu.add_command(label='加载原图', command=self._load_left_image)
        file_menu.add_command(label='加载对比图', command=self._load_right_image)
        file_menu.add_separator()
        file_menu.add_command(label='退出', command=self.root.quit)
        
        help_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label='帮助', menu=help_menu)
        help_menu.add_command(label='使用说明', command=self._show_help)

    def _create_main_layout(self):
        self.main_frame = tk.Frame(self.root, bg='#1e1e1e')
        self.main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        self.image_frame = tk.Frame(self.main_frame, bg='#1e1e1e')
        self.image_frame.pack(fill=tk.BOTH, expand=True)
        
        self.left_panel = ImagePanel(self.image_frame, '原图')
        self.left_panel.frame.pack(side=tk.LEFT, padx=10, pady=10, fill=tk.BOTH, expand=True)
        
        self.middle_frame = tk.Frame(self.image_frame, bg='#1e1e1e', width=100)
        self.middle_frame.pack(side=tk.LEFT, fill=tk.Y, padx=5)
        
        self._create_arrow_buttons()
        
        self.right_panel = ImagePanel(self.image_frame, '对比图')
        self.right_panel.frame.pack(side=tk.LEFT, padx=10, pady=10, fill=tk.BOTH, expand=True)
        
        self.left_panel.sibling_panel = self.right_panel
        self.right_panel.sibling_panel = self.left_panel
        
        self._create_status_bar()

    def _create_arrow_buttons(self):
        self.middle_frame.pack_propagate(False)
        
        self.arrow_left_frame = tk.Frame(self.middle_frame, bg='#1e1e1e')
        self.arrow_left_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        
        self.arrow_left_label = tk.Label(
            self.arrow_left_frame,
            text='←',
            bg='#1e1e1e',
            fg='#4a9eff',
            font=('Arial', 48, 'bold'),
            cursor='hand2'
        )
        self.arrow_left_label.pack(expand=True)
        self.arrow_left_label.bind('<Button-1>', self._on_arrow_left_press)
        self.arrow_left_label.bind('<ButtonRelease-1>', self._on_arrow_left_release)
        self.arrow_left_label.bind('<Leave>', self._on_arrow_left_leave)
        self.arrow_left_label.bind('<Enter>', lambda e: self.arrow_left_label.config(fg='#7fc4ff'))
        
        self.arrow_right_frame = tk.Frame(self.middle_frame, bg='#1e1e1e')
        self.arrow_right_frame.pack(side=tk.BOTTOM, fill=tk.BOTH, expand=True)
        
        self.arrow_right_label = tk.Label(
            self.arrow_right_frame,
            text='→',
            bg='#1e1e1e',
            fg='#4a9eff',
            font=('Arial', 48, 'bold'),
            cursor='hand2'
        )
        self.arrow_right_label.pack(expand=True)
        self.arrow_right_label.bind('<Button-1>', self._on_arrow_right_press)
        self.arrow_right_label.bind('<ButtonRelease-1>', self._on_arrow_right_release)
        self.arrow_right_label.bind('<Leave>', self._on_arrow_right_leave)
        self.arrow_right_label.bind('<Enter>', lambda e: self.arrow_right_label.config(fg='#7fc4ff'))
        
        self.hint_label = tk.Label(
            self.middle_frame,
            text='按住箭头\n临时对比',
            bg='#1e1e1e',
            fg='lightgray',
            font=('Arial', 10),
            justify=tk.CENTER
        )
        self.hint_label.pack(side=tk.TOP, pady=10)

    def _on_arrow_left_press(self, event):
        if self.right_panel.dicom_image.image_array is None:
            self._update_status('对比图区域没有可对比的图像')
            return
        if self.left_panel.dicom_image.image_array is None:
            self._update_status('原图区域没有图像')
            return
        
        if self.left_panel.temp_display_from(self.right_panel):
            self.arrow_left_label.config(fg='#ff6b6b')
            self._update_status('按住中：正在对比图区域查看对比图 - 松开恢复')

    def _on_arrow_left_release(self, event):
        self.left_panel.restore_original_display()
        self.arrow_left_label.config(fg='#4a9eff')
        self._update_status('已恢复原图显示')

    def _on_arrow_left_leave(self, event):
        self.left_panel.restore_original_display()
        self.arrow_left_label.config(fg='#4a9eff')

    def _on_arrow_right_press(self, event):
        if self.left_panel.dicom_image.image_array is None:
            self._update_status('原图区域没有可对比的图像')
            return
        if self.right_panel.dicom_image.image_array is None:
            self._update_status('对比图区域没有图像')
            return
        
        if self.right_panel.temp_display_from(self.left_panel):
            self.arrow_right_label.config(fg='#ff6b6b')
            self._update_status('按住中：正在对比图区域查看原图 - 松开恢复')

    def _on_arrow_right_release(self, event):
        self.right_panel.restore_original_display()
        self.arrow_right_label.config(fg='#4a9eff')
        self._update_status('已恢复对比图显示')

    def _on_arrow_right_leave(self, event):
        self.right_panel.restore_original_display()
        self.arrow_right_label.config(fg='#4a9eff')

    def _create_status_bar(self):
        self.status_frame = tk.Frame(self.root, bg='#2b2b2b', height=30)
        self.status_frame.pack(side=tk.BOTTOM, fill=tk.X)
        
        self.status_label = tk.Label(
            self.status_frame,
            text='就绪 - 请加载DICOM图像',
            bg='#2b2b2b',
            fg='lightgray',
            font=('Arial', 10),
            anchor=tk.W
        )
        self.status_label.pack(side=tk.LEFT, padx=10, pady=5)
        
        self.help_hint = tk.Label(
            self.status_frame,
            text='操作提示: 左键拖动调窗宽窗位 | Ctrl+左键拖动平移 | 滚轮缩放 | 两侧同步',
            bg='#2b2b2b',
            fg='#888888',
            font=('Arial', 9),
            anchor=tk.E
        )
        self.help_hint.pack(side=tk.RIGHT, padx=10, pady=5)

    def _update_status(self, message):
        self.status_label.config(text=message)

    def _load_left_image(self):
        if self.left_panel.load_dicom():
            self._update_status('原图加载成功')

    def _load_right_image(self):
        if self.right_panel.load_dicom():
            self._update_status('对比图加载成功')

    def _show_help(self):
        help_text = '''DICOM医学影像查看器使用说明

【加载图像】
1. 点击"文件"菜单选择"加载原图"或"加载对比图"
2. 或直接点击各面板上的"加载图像"按钮

【窗宽窗位调节】
- 鼠标左键按住并左右拖动：调节窗宽
- 鼠标左键按住并上下拖动：调节窗位
- 点击"重置窗宽窗位"按钮恢复默认值

【缩放功能】
- 鼠标滚轮向上：放大图像
- 鼠标滚轮向下：缩小图像
- 缩放范围：0.1x ~ 10x
- 两侧图像同步缩放

【平移功能】
- 按住Ctrl键 + 鼠标左键拖动：平移图像
- 两侧图像同步平移
- 点击"重置视图"按钮恢复原始位置和缩放

【像素值显示】
- 鼠标悬停在图像上时，会显示当前像素值

【对比功能】
- 按住中间的箭头按钮临时显示对比：
  → 箭头（按住）：在对比图区域临时显示原图，松开恢复
  ← 箭头（按住）：在原图区域临时显示对比图，松开恢复
- 鼠标离开箭头按钮也会自动恢复原显示
- 缩放和平移状态会保持不变

【操作快捷键】
- 左键拖动：调节窗宽窗位
- Ctrl+左键拖动：平移图像
- 滚轮：缩放图像
- 所有操作两侧同步'''
        
        messagebox.showinfo('使用说明', help_text)


def main():
    root = tk.Tk()
    app = DicomViewer(root)
    root.mainloop()


if __name__ == '__main__':
    main()

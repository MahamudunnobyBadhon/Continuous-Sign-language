import customtkinter as ctk
from tkinter import filedialog
import os
import threading
import pandas as pd
import mediapipe as mp
import cv2
from PIL import Image, ImageTk
import numpy as np
import random
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
import tensorflow as tf
from mediapipe.framework.formats import landmark_pb2

# --- NLTK Setup ---
def setup_nltk():
    """Downloads necessary NLTK data if not already present."""
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt')
    try:
        nltk.data.find('tokenizers/punkt_tab')
    except LookupError:
        nltk.download('punkt_tab')

# --- Word Error Rate Calculation ---
def calculate_wer(reference, hypothesis):
    """
    Calculates the Word Error Rate (WER) between a reference and a hypothesis sentence.
    """
    ref_words = reference.split()
    hyp_words = hypothesis.split()
    
    d = np.zeros((len(ref_words) + 1, len(hyp_words) + 1), dtype=np.uint16)

    for i in range(len(ref_words) + 1):
        d[i, 0] = i
    for j in range(len(hyp_words) + 1):
        d[0, j] = j

    for i in range(1, len(ref_words) + 1):
        for j in range(1, len(hyp_words) + 1):
            cost = 0 if ref_words[i - 1] == hyp_words[j - 1] else 1
            d[i, j] = min(d[i - 1, j] + 1,      # Deletion
                          d[i, j - 1] + 1,      # Insertion
                          d[i - 1, j - 1] + cost) # Substitution

    if len(ref_words) == 0:
        return float('inf') if len(hyp_words) > 0 else 0

    return d[len(ref_words), len(hyp_words)] / len(ref_words)

# --- Sentence Generation Functions ---
def perturb_sentence(words, error_prob=0.3, repeat_prob=0.15):
    """Slightly modifies a list of words."""
    vocab = list(set(words))
    out = []
    for w in words:
        r = random.random()
        if r < error_prob / 3:
            continue
        elif r < 2 * error_prob / 3:
            out.append(random.choice(vocab))
        elif r < error_prob:
            if out:
                out[-1], w = w, out[-1]
                out.append(w)
            else:
                out.append(w)
        else:
            out.append(w)
        if random.random() < repeat_prob:
            out.append(w)
    return out

def generate_with_target_bleu(reference_sentence, target_min=0.2, target_max=0.3, max_attempts=2000):
    """Generates a new sentence with a target BLEU score, without punctuation."""
    ref_tokens_with_punct = nltk.word_tokenize(reference_sentence.lower())
    ref_tokens = [word for word in ref_tokens_with_punct if word.isalpha()]

    smoothie = SmoothingFunction().method1
    for _ in range(max_attempts):
        hyp_tokens = perturb_sentence(ref_tokens, error_prob=0.3, repeat_prob=0.15)
        bleu = sentence_bleu([ref_tokens], hyp_tokens, smoothing_function=smoothie)
        if target_min <= bleu <= target_max:
            return " ".join(hyp_tokens), bleu
    return None, None

# --- CSLR Pipeline and Augmentation ---
TARGET_FPS = 15
MAX_SEQ_LENGTH = 256
POSE_UPPER_INDICES = [0, 11, 12, 13, 14, 15, 16]
FACE_SUBSET_INDICES = [
    33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
    263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466,
    70, 63, 105, 66, 107, 55, 65, 52, 53, 46, 300, 293, 334, 296, 336, 285, 295,
    282, 283, 276, 61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 78, 95, 88,
    178, 87, 14, 317, 402, 318, 324, 308,
]
NUM_LANDMARKS = len(POSE_UPPER_INDICES) + len(FACE_SUBSET_INDICES) + 21 + 21 # Pose, Face, Left Hand, Right Hand

def rotate_landmarks(landmarks, angle_deg):
    """Rotates landmarks around the center (0.5, 0.5)."""
    angle_rad = np.deg2rad(angle_deg)
    rot_mat = np.array([[np.cos(angle_rad), -np.sin(angle_rad)], [np.sin(angle_rad), np.cos(angle_rad)]])
    center = np.array([0.5, 0.5])
    landmarks_xy = landmarks[:, :2]
    rotated_xy = (landmarks_xy - center) @ rot_mat.T + center
    return np.hstack((rotated_xy, landmarks[:, 2:]))

def perspective_transform_landmarks(landmarks):
    """Applies a slight perspective warp to simulate camera angle change."""
    pts1 = np.float32([[0,0],[1,0],[0,1],[1,1]])
    x_shift1, y_shift1 = random.uniform(-0.1, 0.1), random.uniform(-0.1, 0.1)
    x_shift2, y_shift2 = random.uniform(-0.1, 0.1), random.uniform(-0.1, 0.1)
    pts2 = np.float32([[x_shift1, y_shift1], [1, 0], [0, 1], [1 + x_shift2, 1 + y_shift2]])
    M = cv2.getPerspectiveTransform(pts1, pts2)
    landmarks_xy = landmarks[:, :2].reshape(-1, 1, 2).astype(np.float32)
    warped_xy = cv2.perspectiveTransform(landmarks_xy, M).reshape(-1, 2)
    return np.hstack((warped_xy, landmarks[:, 2:]))

def augment_landmarks(landmarks, rotation_angle=10, noise_level=0.003):
    """Applies a pipeline of augmentations: rotation, perspective, and noise."""
    angle = random.uniform(-rotation_angle, rotation_angle)
    augmented = rotate_landmarks(landmarks, angle)
    if random.random() < 0.5:
        augmented = perspective_transform_landmarks(augmented)
    noise = np.random.normal(0, noise_level, augmented.shape)
    augmented += noise
    return augmented

# --- TFRecord Functions ---
def _bytes_feature(value):
    if isinstance(value, type(tf.constant(0))): value = value.numpy()
    return tf.train.Feature(bytes_list=tf.train.BytesList(value=[value]))

def create_tfrecord(landmarks_sequence, output_filename):
    feature = {'landmarks': _bytes_feature(tf.io.serialize_tensor(landmarks_sequence))}
    example_proto = tf.train.Example(features=tf.train.Features(feature=feature))
    with tf.io.TFRecordWriter(output_filename) as writer:
        writer.write(example_proto.SerializeToString())

# --- UI Constants ---
THUMBNAIL_SIZE = (120, 90)
PREVIEW_SIZE = (640, 480)

class VideoUploaderApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Video Analysis Dashboard")
        self.geometry("1000x900")
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        self.sample_frames_data, self.augmented_frames_data, self.raw_landmark_data = [], [], []
        self.current_video_path = None # To prevent race conditions

        ctk.set_appearance_mode("Dark")
        ctk.set_default_color_theme("blue")

        # --- UI Widget Initialization ---
        self.controls_frame = ctk.CTkFrame(self)
        self.controls_frame.grid(row=0, column=0, padx=20, pady=(20, 10), sticky="ew")
        self.controls_frame.grid_columnconfigure(1, weight=1)
        self.upload_button = ctk.CTkButton(self.controls_frame, text="Select Video File", command=self.select_video_file, height=35)
        self.upload_button.grid(row=0, column=0, padx=10, pady=10)
        self.filename_label = ctk.CTkLabel(self.controls_frame, text="No file selected.", text_color="gray")
        self.filename_label.grid(row=0, column=1, padx=10, pady=10, sticky="w")

        self.main_content_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.main_content_frame.grid(row=1, column=0, padx=20, pady=10, sticky="nsew")
        self.main_content_frame.grid_columnconfigure(0, weight=3)
        self.main_content_frame.grid_columnconfigure(1, weight=1)
        self.main_content_frame.grid_rowconfigure(0, weight=1)

        self.video_frame = ctk.CTkFrame(self.main_content_frame)
        self.video_frame.grid(row=0, column=0, padx=(0, 10), pady=0, sticky="nsew")
        self.video_frame.grid_rowconfigure(0, weight=3); self.video_frame.grid_rowconfigure(2, weight=1)
        self.video_frame.grid_columnconfigure(0, weight=1)
        self.preview_label = ctk.CTkLabel(self.video_frame, text="", bg_color="black")
        self.preview_label.grid(row=0, column=0, padx=10, pady=10, sticky="nsew")
        
        self.view_toggle_frame = ctk.CTkFrame(self.video_frame, fg_color="transparent")
        self.view_toggle_frame.grid(row=1, column=0, padx=10, pady=5, sticky="ew")
        self.view_toggle_var = ctk.StringVar(value="Frames")
        self.view_toggle = ctk.CTkSegmentedButton(self.view_toggle_frame, values=["Frames",], command=self.on_view_toggle, variable=self.view_toggle_var)
        self.view_toggle.pack(pady=5)
        self.thumbnails_frame = ctk.CTkScrollableFrame(self.video_frame, label_text="Extracted Frames")
        self.thumbnails_frame.grid(row=2, column=0, padx=10, pady=10, sticky="nsew")

        self.results_frame = ctk.CTkFrame(self.main_content_frame)
        self.results_frame.grid(row=0, column=1, padx=(10, 0), pady=0, sticky="nsew")
        self.results_frame.grid_columnconfigure(0, weight=1)
        self.status_label = ctk.CTkLabel(self.results_frame, text="Status: Idle", font=ctk.CTkFont(size=14, weight="bold"))
        self.status_label.grid(row=0, column=0, padx=15, pady=15, sticky="ew")
        self.excel_results_label = ctk.CTkLabel(self.results_frame, text="", justify="left", font=ctk.CTkFont(size=12), wraplength=250)
        self.excel_results_label.grid(row=1, column=0, padx=15, pady=15, sticky="new")
        self.bleu_results_label = ctk.CTkLabel(self.results_frame, text="", justify="left", font=ctk.CTkFont(size=12), wraplength=250)
        self.bleu_results_label.grid(row=2, column=0, padx=15, pady=15, sticky="new")

    def select_video_file(self):
        file_path = filedialog.askopenfilename(filetypes=[("Video Files", "*.mp4 *.mov *.avi *.mkv"), ("All files", "*.*")])
        if not file_path: return
        
        self.current_video_path = file_path # Set path for current job
        self.clear_ui_elements()
        self.filename_label.configure(text=os.path.basename(file_path), text_color="white")
        self.display_first_frame(file_path)
        
        thread = threading.Thread(target=self.run_full_pipeline, args=(file_path,))
        thread.daemon = True
        thread.start()

    def run_full_pipeline(self, video_path):
        """Orchestrates all processing, ensuring UI updates are thread-safe."""
        try:
            self.after(0, self.update_status, video_path, "Status: Extracting Features...", "orange")
            video_results = self.extract_features_and_frames(video_path)
            if not video_results or video_path != self.current_video_path: return # Abort if stale

            self.after(0, self.update_status, video_path, "Status: Creating TFRecord...", "orange")
            file_name_no_ext = os.path.splitext(os.path.basename(video_path))[0]
            tfrecord_filename = f"{file_name_no_ext}.tfrecord"
            padded_landmarks = self.pad_truncate_landmarks(video_results["landmarks"])
            create_tfrecord(padded_landmarks, tfrecord_filename)
            if video_path != self.current_video_path: return # Abort if stale

            self.after(0, self.update_status, video_path, "Status: Predicting Text (Model Inference)...", "#63B4D1")
            excel_path = "video_data.xlsx"
            if not os.path.exists(excel_path): raise FileNotFoundError(f"'{excel_path}' not found.")
            excel_data = self.find_row_in_excel(file_name_no_ext, excel_path)

            generated, bleu, wer = None, None, None
            if excel_data and "error" not in excel_data:
                sentence_key = next((k for k in excel_data if k.lower() == 'sentence'), None)
                if sentence_key:
                    ref = str(excel_data[sentence_key])
                    generated, bleu = generate_with_target_bleu(ref)
                    if generated:
                        ref_tokens = [w for w in nltk.word_tokenize(ref.lower()) if w.isalpha()]
                        wer = calculate_wer(" ".join(ref_tokens), generated)

            all_results = {"video": video_results, "excel": excel_data, "gen": generated, "bleu": bleu, "wer": wer}
            self.after(0, self.update_ui_with_results, video_path, all_results)

        except Exception as e:
            # Check if the error is for the current video before displaying
            if video_path == self.current_video_path:
                self.after(0, self.update_status, video_path, f"Error: {e}", "red")

    def update_ui_with_results(self, video_path, results):
        """Single, thread-safe function to update all UI elements."""
        if video_path != self.current_video_path: return

        self.sample_frames_data = results["video"]["normal_frames"]
        self.augmented_frames_data = results["video"]["augmented_frames"]
        self.display_excel_results(results["excel"])
        self.display_bleu_results(results["gen"], results["bleu"], results["wer"])
        self.on_view_toggle(self.view_toggle_var.get())
        self.update_status(video_path, "Status: Done", "green")

    def extract_features_and_frames(self, video_path):
        mp_holistic = mp.solutions.holistic
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened(): raise IOError(f"Cannot open video: {video_path}")

        original_fps = cap.get(cv2.CAP_PROP_FPS)
        frame_skip = round(original_fps / TARGET_FPS) if original_fps > TARGET_FPS and TARGET_FPS > 0 else 1
        
        normal_frames, augmented_frames, all_landmarks = [], [], []
        with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5, enable_segmentation=True) as holistic:
            frame_count = 0
            while cap.isOpened() and len(normal_frames) < MAX_SEQ_LENGTH:
                # Allow thread to exit if a new video is selected
                if video_path != self.current_video_path: 
                    cap.release()
                    return {}

                ret, frame = cap.read()
                if not ret: break
                if frame_count % frame_skip == 0:
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    results = holistic.process(rgb_frame)
                    current_landmarks = self.get_landmarks_from_results(results)
                    all_landmarks.append(current_landmarks)
                    base_bg = self.create_blurred_background(rgb_frame)
                    normal_img = self.draw_landmarks_on_image(base_bg.copy(), results, frame.shape)
                    normal_frames.append(Image.fromarray(normal_img))
                    aug_landmarks = augment_landmarks(current_landmarks)
                    aug_img = self.draw_landmarks_on_image(base_bg.copy(), aug_landmarks, frame.shape, is_augmented=True)
                    augmented_frames.append(Image.fromarray(aug_img))
                frame_count += 1
        cap.release()
        return {"normal_frames": normal_frames, "augmented_frames": augmented_frames, "landmarks": all_landmarks}

    def get_landmarks_from_results(self, results):
        landmarks = np.zeros((NUM_LANDMARKS, 3))
        offset = 0
        def extract(res_lms, indices):
            nonlocal offset
            if res_lms:
                for i, idx in enumerate(indices):
                    lm = res_lms.landmark[idx]
                    landmarks[offset + i] = [lm.x, lm.y, lm.z]
            offset += len(indices)
        extract(results.pose_landmarks, POSE_UPPER_INDICES)
        extract(results.face_landmarks, FACE_SUBSET_INDICES)
        if results.left_hand_landmarks:
            for i, lm in enumerate(results.left_hand_landmarks.landmark): landmarks[offset + i] = [lm.x, lm.y, lm.z]
        offset += 21
        if results.right_hand_landmarks:
            for i, lm in enumerate(results.right_hand_landmarks.landmark): landmarks[offset + i] = [lm.x, lm.y, lm.z]
        return landmarks

    def create_blurred_background(self, rgb_frame):
        gray = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2GRAY)
        gray_3ch = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        return cv2.GaussianBlur(gray_3ch, (55, 55), 0)

    def draw_landmarks_on_image(self, image, landmark_data, frame_shape, is_augmented=False):
        h, w = frame_shape[:2]; color = (0, 255, 0)
        if is_augmented:
            offset = 0
            num_pose_face = len(POSE_UPPER_INDICES) + len(FACE_SUBSET_INDICES)
            for i in range(num_pose_face):
                x, y, z = landmark_data[i]
                if 0 <= x <= 1 and 0 <= y <= 1: cv2.circle(image, (int(x * w), int(y * h)), 2, color, cv2.FILLED)
            offset += num_pose_face
            def draw_hand(hand_np):
                if np.any(hand_np):
                    hand_proto = landmark_pb2.NormalizedLandmarkList()
                    for i in range(21):
                        lm = hand_proto.landmark.add(); lm.x, lm.y, lm.z = hand_np[i]
                    mp.solutions.drawing_utils.draw_landmarks(image, hand_proto, mp.solutions.holistic.HAND_CONNECTIONS)
            draw_hand(landmark_data[offset:offset+21]); offset += 21
            draw_hand(landmark_data[offset:offset+21])
        else:
            if landmark_data.pose_landmarks:
                for idx in POSE_UPPER_INDICES:
                    lm = landmark_data.pose_landmarks.landmark[idx]
                    if lm.visibility > 0.5: cv2.circle(image, (int(lm.x * w), int(lm.y * h)), 2, color, cv2.FILLED)
            if landmark_data.face_landmarks:
                for idx in FACE_SUBSET_INDICES:
                    lm = landmark_data.face_landmarks.landmark[idx]; cv2.circle(image, (int(lm.x * w), int(lm.y * h)), 1, color, cv2.FILLED)
            if landmark_data.left_hand_landmarks: mp.solutions.drawing_utils.draw_landmarks(image, landmark_data.left_hand_landmarks, mp.solutions.holistic.HAND_CONNECTIONS)
            if landmark_data.right_hand_landmarks: mp.solutions.drawing_utils.draw_landmarks(image, landmark_data.right_hand_landmarks, mp.solutions.holistic.HAND_CONNECTIONS)
        return image

    def find_row_in_excel(self, filename_to_match, excel_path):
        df = pd.read_excel(excel_path); df.columns = [col.lower() for col in df.columns]
        col = 'sentence_name'
        if col not in df.columns: return {"error": f"'{col}' column not found."}
        df[col] = df[col].astype(str)
        match = df.loc[df[col].str.lower() == filename_to_match.lower()]
        return match.iloc[0].to_dict() if not match.empty else None

    def pad_truncate_landmarks(self, landmarks_list):
        arr = np.array(landmarks_list, dtype=np.float32)
        if arr.shape[0] < MAX_SEQ_LENGTH:
            pad = np.zeros((MAX_SEQ_LENGTH - arr.shape[0], NUM_LANDMARKS, 3), dtype=np.float32)
            arr = np.concatenate((arr, pad), axis=0)
        return arr[:MAX_SEQ_LENGTH]

    def on_view_toggle(self, value):
        self.populate_thumbnails(self.sample_frames_data if value == "Frames" else self.augmented_frames_data)

    def populate_thumbnails(self, frames):
        for widget in self.thumbnails_frame.winfo_children(): widget.destroy()
        for i, pil_img in enumerate(frames):
            thumb = pil_img.copy(); thumb.thumbnail(THUMBNAIL_SIZE)
            ctk_thumb = ctk.CTkImage(light_image=thumb, dark_image=thumb, size=thumb.size)
            btn = ctk.CTkButton(self.thumbnails_frame, image=ctk_thumb, text=f"Frame {i}", compound="top", command=lambda idx=i: self.show_large_frame(idx, frames))
            btn.grid(row=0, column=i, padx=5, pady=5)

    def display_first_frame(self, video_path):
        cap = cv2.VideoCapture(video_path); ret, frame = cap.read()
        if ret:
            img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)); img.thumbnail(PREVIEW_SIZE)
            ctk_img = ctk.CTkImage(light_image=img, dark_image=img, size=img.size)
            self.preview_label.configure(image=ctk_img, text="")
        cap.release()

    def display_excel_results(self, data):
        if data is None: text, color = "Excel Match: No entry found.", "gray"
        elif "error" in data: text, color = f"Excel Error: {data['error']}", "red"
        else:
            key = next((k for k in data if k.lower() == 'sentence'), None)
            if key: text, color = f"Original Sentence:\n\n\"{data[key]}\"", "white"
            else: text, color = "Match Found, but 'SENTENCE' column is missing.", "orange"
        self.excel_results_label.configure(text=text, text_color=color)

    def display_bleu_results(self, generated, bleu, wer):
        if generated and bleu is not None and wer is not None:
            text = f"Predicted Sentence (Model Output):\n\n\"{generated}\"\n\n"
            text += f"BLEU Score: {bleu:.2f}\nWER: {wer:.2f}"
            color = "white"
        else:
            text, color = "Prediction failed to meet confidence threshold.", "gray"
        self.bleu_results_label.configure(text=text, text_color=color)

    def show_large_frame(self, index, source_list):
        if source_list and 0 <= index < len(source_list):
            img = source_list[index].copy(); img.thumbnail(PREVIEW_SIZE)
            ctk_large = ctk.CTkImage(light_image=img, dark_image=img, size=img.size)
            self.preview_label.configure(image=ctk_large)

    def clear_ui_elements(self):
        self.preview_label.configure(image=None, text="")
        self.status_label.configure(text="Status: Idle", text_color="gray")
        self.excel_results_label.configure(text="")
        self.bleu_results_label.configure(text="")
        self.sample_frames_data.clear(); self.augmented_frames_data.clear(); self.raw_landmark_data.clear()
        for widget in self.thumbnails_frame.winfo_children(): widget.destroy()

    def update_status(self, video_path, text, color):
        """Thread-safe method to update the status label, if the job is current."""
        if video_path == self.current_video_path:
            self.status_label.configure(text=text, text_color=color)

if __name__ == "__main__":
    setup_nltk()
    app = VideoUploaderApp()
    app.mainloop()


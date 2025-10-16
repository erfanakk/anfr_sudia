from datetime import datetime
import os
import cv2
import json
import torch
import numpy as np
from ultralytics import YOLO
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
import torch.nn as nn
from sort.sort import Sort
import logging
import sys

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('lpr_system.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

class CarTracker:
    def __init__(self, max_frames_missing: int = 30):
        self.tracked_cars: Dict[int, Dict] = defaultdict(dict)
        self.max_frames_missing = max_frames_missing
        self.sort_tracker = Sort(max_age=30, min_hits=2, iou_threshold=0.3)
        self.car_centers: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
        self.direction_threshold = 2  
        self.min_points_for_direction = 2
        self.direction_history: Dict[int, List[str]] = defaultdict(list)
        self.max_direction_history = 3
        self.frame_width = None
        self.frame_height = None
        self.last_direction = None 
        logger.info(f"Initialized CarTracker with max_frames_missing={max_frames_missing}")
    
    def _calculate_direction(self, car_id: int, current_center: Tuple[int, int]) -> str:
        """Calculate the direction of car movement based on its center position history."""
        if len(self.car_centers[car_id]) < self.min_points_for_direction:
           
            if self.last_direction:
                return self.last_direction
            return "Unknown"  
        
        recent_centers = self.car_centers[car_id][-self.min_points_for_direction:]
        start_center = recent_centers[0]
        end_center = recent_centers[-1]
        
        dx = end_center[0] - start_center[0]
        dy = end_center[1] - start_center[1]
        
        movement = np.sqrt(dx*dx + dy*dy)
        
        if movement < self.direction_threshold:
            return self.last_direction if self.last_direction else "Right"
        

        if abs(dx) > abs(dy):
            new_direction = "Right" if dx > 0 else "Left"
        else:
            new_direction = "Down" if dy > 0 else "Up"
        
        self.direction_history[car_id].append(new_direction)
        if len(self.direction_history[car_id]) > self.max_direction_history:
            self.direction_history[car_id].pop(0)
        
        if len(self.direction_history[car_id]) >= 2:
            from collections import Counter
            direction_counts = Counter(self.direction_history[car_id])
            final_direction = direction_counts.most_common(1)[0][0]
            self.last_direction = final_direction
            return final_direction
        
        self.last_direction = new_direction
        return new_direction
    
    def update(self, detections: List[Tuple[int, int, int, int, float]]) -> List[Tuple[int, int, int, int, int]]:
        """Update the tracker with car detections using SORT."""
        if not detections:
            return []
        
        if self.frame_width is None and len(detections) > 0:
            max_x = max(det[2] for det in detections)
            self.frame_width = max_x
            self.frame_height = max(det[3] for det in detections)
            logger.info(f"Frame dimensions set to: {self.frame_width}x{self.frame_height}")
        
        logger.debug(f"Updating tracker with {len(detections)} detections")
        dets = np.array(detections)
        tracked_objects = self.sort_tracker.update(dets)
        logger.debug(f"Tracker returned {len(tracked_objects)} tracked objects")
        
        for track in tracked_objects:
            x1, y1, x2, y2, track_id = [int(x) for x in track]
            current_center = ((x1 + x2) // 2, (y1 + y2) // 2)
            
            if track_id not in self.tracked_cars:
                # logger.info(f"New car detected with ID: {track_id}")
                self.tracked_cars[track_id] = {
                    'bbox': (x1, y1, x2, y2),
                    'plate_text': None,
                    'has_confident_plate': False,
                    'frames_since_detection': 0,
                    'direction': 'Right'  
                }
            
            self.car_centers[track_id].append(current_center)
            if len(self.car_centers[track_id]) > 5:
                self.car_centers[track_id].pop(0)
            
            if len(self.car_centers[track_id]) >= self.min_points_for_direction:
                direction = self._calculate_direction(track_id, current_center)
                self.tracked_cars[track_id]['direction'] = direction
            
            self.tracked_cars[track_id]['bbox'] = (x1, y1, x2, y2)
            self.tracked_cars[track_id]['frames_since_detection'] = 0
        
        return tracked_objects

    def increment_frames(self):
        """Increment frame counter and remove old tracks."""
        removed_tracks = []
        for car_id in list(self.tracked_cars.keys()):
            self.tracked_cars[car_id]['frames_since_detection'] += 1
            if self.tracked_cars[car_id]['frames_since_detection'] > self.max_frames_missing:
                removed_tracks.append(car_id)
                del self.tracked_cars[car_id]


class DetectionLogger:
    def __init__(self,path_save):
        self.json_dir = Path(path_save)
        self.json_dir.mkdir(exist_ok=True)
        self.current_date = datetime.now().strftime('%Y-%m-%d')
        self.detections = defaultdict(list)
        self._load_existing_data()
    
    def _load_existing_data(self):
        """Load existing detection data for the current date."""
        json_file = self.json_dir / f"{self.current_date}.json"
        if json_file.exists():
            try:
                with open(json_file, 'r') as f:
                    self.detections = defaultdict(list, json.load(f))
                logger.info(f"Loaded existing detection data for {self.current_date}")
            except json.JSONDecodeError:
                logger.warning(f"Error loading existing detection data for {self.current_date}")
    
    def _save_detections(self):
        """Save current detections to JSON file."""
        json_file = self.json_dir / f"{self.current_date}.json"
        try:
            with open(json_file, 'w') as f:
                json.dump(dict(self.detections), f, indent=4)
            logger.info(f"Saved detection data to {json_file}")
        except Exception as e:
            logger.error(f"Error saving detection data: {e}")
    
    def log_detection(self, car_id: int, plate_text: str, car_color: str, direction: str, car_make: str):
        """Log a car detection with its details."""
        now = datetime.now()
        timestamp = now.strftime('%H:%M:%S')
        detection_info = {
            'timestamp': timestamp,
            'car_id': car_id,
            'plate_text': plate_text,
            'car_color': car_color,
            'direction': direction,
            'car_make': car_make
        }
        
        current_date = now.strftime('%Y-%m-%d')
        if current_date != self.current_date:
            self._save_detections()
            self.current_date = current_date
            self.detections = defaultdict(list)
            self._load_existing_data()
        
        self.detections[str(car_id)].append(detection_info)
        self._save_detections()

class LicensePlateRecognizer:
    def __init__(self, config_path: str):
        """Initialize the LPR system with configuration and models."""
        logger.info(f"Initializing LPR system with config: {config_path}")
        with open(config_path, 'r') as f:
            self.config = json.load(f)
        
        logger.info("Loading YOLO models...")
        self.car_detector = YOLO(r'models\yolov8n.pt')
        self.plate_detector = YOLO(self.config['weightsPlate'])
        self.char_detector = YOLO(self.config['weightsChar'])
        self.logo_detector = YOLO(self.config["weightsLogo_detection"])
        self.logo_classifier = YOLO(self.config["weightsLogo_classification"])
        self.color_classifier = YOLO(self.config["weightscolor_classification"])
        self.logo_conf = self.config.get("logo_conf", 0.4)
        self.cls_conf = self.config.get("logo_cls_conf", 0.5)
        self.char_classifier = self._load_char_classifier()
        logger.info("All models loaded successfully")
        

        self.tracker = CarTracker()
        self.detection_logger = DetectionLogger(self.config['json_save_path'])
        

        self.base_car_dir = Path(self.config.get('dirSave', 'cars'))
        self.base_plate_dir = Path(self.config.get('dirSave_plate', 'plate'))
        self.base_car_dir.mkdir(exist_ok=True)
        self.base_plate_dir.mkdir(exist_ok=True)


        logger.info(f"Created directories: {self.base_car_dir}, {self.base_plate_dir}")
        
        self.char_mapping = {i: char for i, char in enumerate(self.config['lines'][0]['classesString'])}
        logger.info(f"Character mapping initialized with {len(self.char_mapping)} characters")

    def _load_char_classifier(self) -> torch.nn.Module:
        """Load the character classification model."""
        logger.info(f"Loading character classifier from: {self.config['modelPathClassification']}")
        class CNN(nn.Module):
            def __init__(self, num_classes: int):
                super().__init__()
                self.features = nn.Sequential(
                    nn.Conv2d(3, 64, kernel_size=4, padding=2),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2),
                    nn.BatchNorm2d(64),
                    nn.Dropout(0.25),

                    nn.Conv2d(64, 64, kernel_size=4, padding=2),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2),
                    nn.BatchNorm2d(64),
                    nn.Dropout(0.25),

                    nn.Conv2d(64, 64, kernel_size=4, padding=2),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2),
                    nn.BatchNorm2d(64),
                    nn.Dropout(0.25),

                    nn.Conv2d(64, 32, kernel_size=2, padding=1),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2),
                    nn.BatchNorm2d(32),
                    nn.Dropout(0.25),
                )
                self.classifier = nn.Sequential(
                    nn.Flatten(),
                    nn.Linear(32 * 4 * 4, 64),
                    nn.ReLU(inplace=True),
                    nn.Dropout(0.5),
                    nn.Linear(64, num_classes),
                )

            def forward(self, x):
                x = self.features(x)
                return self.classifier(x)

        num_classes = len(self.config['lines'][0]['classesString'])
        model = CNN(num_classes=num_classes)
        state_dict = torch.load(self.config['modelPathClassification'], map_location='cpu')
        model.load_state_dict(state_dict)
        model.eval()
        logger.info("Character classifier loaded successfully")
        return model

    def _save_detection(self, image: np.ndarray, detection_id: str, is_car: bool = True):
        """Save detected car or plate image."""
        now = datetime.now()
        path = Path(f"{now.year}/{now.month:02d}/{now.day:02d}")
        timestamp = now.strftime("%H-%M-%S")
        
        base_dir = self.base_car_dir if is_car else self.base_plate_dir
        save_dir = base_dir / path
        save_dir.mkdir(parents=True, exist_ok=True)
        filename = f"{detection_id}_{timestamp}.jpg"
        save_path = save_dir / filename
        cv2.imwrite(str(save_path), image)
        logger.info(f"Saved {'car' if is_car else 'plate'} image: {save_path}")

    def _process_plate(self, plate_image: np.ndarray) -> Tuple[str, bool]:
        """Process the plate image to detect and classify characters."""
        logger.debug("Processing plate image for character detection")
        char_results = self.char_detector(plate_image, conf=self.config.get('char_conf_detection', 0.35), verbose=False)
        characters = []
        all_confident = True
        
        valid_letters = set(['A', 'B', 'D', 'E', 'G', 'H', 'J', 'K', 'L', 'N', 'R', 'S', 'T', 'U', 'V', 'X', 'Z'])
        
        for result in char_results:
            boxes = result.boxes
            for box in boxes:
                if box.conf[0] > self.config.get('char_conf_detection', 0.35):
                    x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                    char_img = plate_image[y1:y2, x1:x2]
                    char_img = cv2.resize(char_img, (self.config['img_sizeStr'], self.config['img_sizeStr']))
                    char_img = torch.from_numpy(char_img).float() / 255.0
                    char_img = char_img.permute(2, 0, 1).unsqueeze(0)
                    
                    with torch.no_grad():
                        output = self.char_classifier(char_img)
                        probs = torch.softmax(output, dim=1)
                        pred_prob, pred_class = probs.max(1)
                        pred_class = pred_class.item()
                        pred_prob = pred_prob.item()
                        
                        characters.append((x1, self.char_mapping[pred_class]))
                        if pred_prob <= self.config.get('char_conf_classification', 0.4):
                            all_confident = False
                            logger.debug(f"Low confidence character detection: {self.char_mapping[pred_class]} ({pred_prob:.2f})")
        
        if characters and all_confident:
            characters.sort(key=lambda x: x[0])
            plate_text = ''.join([char for _, char in characters])
            

            if len(plate_text) >= 4:  

                numbers = ''.join(c for c in plate_text if c.isdigit())
                letters = ''.join(c for c in plate_text if c.isalpha())
                
                if numbers and len(letters) >= 3:

                    last_three = letters[-3:]
                    if len(last_three) == 3 and all(letter in valid_letters for letter in last_three):
                        logger.info(f"Successfully recognized plate with valid format: {plate_text}")
                        return plate_text, True
                    else:
                        logger.warning(f"Plate text does not end with 3 valid letters: {plate_text}")
                else:
                    logger.warning(f"Plate text does not have enough numbers or letters: {plate_text}")
            else:
                logger.warning(f"Plate text too short for validation: {plate_text}")
            
        # logger.warning("Failed to recognize plate with sufficient confidence or invalid format")
        return "", False

    def _detect_car_make(self, car_img: np.ndarray) -> str:
        """Return make/company inferred from *car_img* via logo → classify."""
        if car_img is None or car_img.size == 0:
            return "Unknown"

        # logo detection 
        det_res = self.logo_detector(car_img, conf=self.logo_conf, verbose=False)[0]
        if det_res is None or not len(det_res.boxes):
            return "Unknown"
        best_box = max(det_res.boxes, key=lambda b: float(b.conf[0]))
        (x1, y1, x2, y2) = map(int, best_box.xyxy[0].cpu().numpy())
        
        # increase ROI 
        width = x2 - x1
        height = y2 - y1
        pad_x = int(width * 0.25)  
        pad_y = int(height * 0.25)
        

        x1 = max(0, x1 - pad_x)
        y1 = max(0, y1 - pad_y)
        x2 = min(car_img.shape[1], x2 + pad_x)
        y2 = min(car_img.shape[0], y2 + pad_y)
        
        logo_roi = car_img[y1:y2, x1:x2]

        # logo classification
        cls_res = self.logo_classifier(logo_roi, verbose=False , imgsz=160 , conf=self.config.get('logo_cls_conf', 0.5))[0]
        if cls_res is None or getattr(cls_res, "probs", None) is None:
            return "Unknown"
        probs: torch.Tensor = cls_res.probs
        conf, cls_id = float(probs.top1conf), int(probs.top1)
        make_name = cls_res.names[cls_id]
        # logger.info("Logo classified as %s (%.2f)", make_name, conf)
        return make_name

    def _detect_car_color(self, car_image):
        """Detect the dominant color of a car using YOLO color classification model"""
        if car_image is None or car_image.size == 0:
            return "Unknown"

        # color classification
        results = self.color_classifier(car_image, verbose=False, imgsz=160,conf=self.config.get('color_cls_conf', 0.5))[0]
        if results is None or getattr(results, "probs", None) is None:
            return "Unknown"
        
        probs: torch.Tensor = results.probs
        conf, cls_id = float(probs.top1conf), int(probs.top1)
        color_name = results.names[cls_id]
        return color_name

    def process_frame(self, frame: np.ndarray) -> List[Dict]:
        """Process a video frame to detect and recognize license plates."""
        logger.debug("Processing new frame")
        car_results = self.car_detector(frame, classes=[2], conf=self.config.get('car_conf', 0.35), verbose=False)
        detections = []
        car_detections = []
        
        for result in car_results:
            boxes = result.boxes
            for box in boxes:
                if box.conf[0] > self.config.get('car_conf', 0.4):
                    x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                    conf = float(box.conf[0].cpu().numpy())
                    car_detections.append((x1, y1, x2, y2, conf))
                    logger.debug(f"Car detected with confidence: {conf:.2f}")
        
        tracked_objects = self.tracker.update(car_detections)
        logger.debug(f"Tracking {len(tracked_objects)} cars")
        
        for track in tracked_objects:
            x1 = int(track[0])
            y1 = int(track[1])
            x2 = int(track[2])
            y2 = int(track[3])
            track_id = int(track[4])
            car_id = track_id
            
            if not self.tracker.tracked_cars[car_id].get('has_confident_plate', False):
                
                car_image = frame[y1:y2, x1:x2]
                
                plate_results = self.plate_detector(car_image, conf=self.config.get('plate_conf', 0.4), verbose=False,imgsz=640)
                
                for plate_result in plate_results:
                    plate_boxes = plate_result.boxes
                    for plate_box in plate_boxes:
                        if plate_box.conf[0] > self.config.get('plate_conf', 0.4):
                            px1, py1, px2, py2 = map(int, plate_box.xyxy[0].cpu().numpy())
                            plate_area = (px2 - px1) * (py2 - py1)
                            
                            if plate_area >= self.config.get('min_plate_area', 1000):
                                logger.debug(f"Processing plate for car {car_id} with area: {plate_area}")
                                
                                plate_image = car_image[py1:py2, px1:px2]
                                plate_text, confident = self._process_plate(plate_image)
                                if confident:

                                    car_color = self._detect_car_color(car_image)                                    
                                    car_direction = self.tracker.tracked_cars[car_id]['direction']
                                    car_make = self._detect_car_make(car_image)
                                    
                                    self.detection_logger.log_detection(
                                        car_id=car_id,
                                        plate_text=plate_text,
                                        car_color=car_color,
                                        direction=car_direction,
                                        car_make=car_make
                                    )
                                    
                                    self.tracker.tracked_cars[car_id]['plate_text'] = plate_text
                                    self.tracker.tracked_cars[car_id]['has_confident_plate'] = True
                                    self._save_detection(car_image, f"car_{car_id}")
                                    self._save_detection(plate_image, f"plate_{plate_text}", is_car=False)
                                    detections.append({
                                        'car_id': car_id,
                                        'plate_text': plate_text,
                                        'car_color': car_color,
                                        'direction': car_direction,
                                        'car_make': car_make,
                                        'bbox': (x1, y1, x2, y2)
                                    })
                                    logger.info(f"Successfully processed car {car_id} with plate {plate_text}, color {car_color}, make {car_make}, and direction {car_direction}")
        
        self.tracker.increment_frames()
        return detections

def main():
    """Main function to run the LPR system on a video source."""
    logger.info("Starting LPR system")
    lpr = LicensePlateRecognizer('config.json')
    cap = cv2.VideoCapture(lpr.config['lines'][0]['source'])
    logger.info(f"Opened video source: {lpr.config['lines'][0]['source']}")
    
    frame_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            logger.warning("Failed to read frame from video source")
            break
            
        frame_count += 1
        logger.debug(f"Processing frame {frame_count}")
        detections = lpr.process_frame(frame)
        
        # for det in detections:
        #     x1, y1, x2, y2 = det['bbox']
        #     cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        #     cv2.putText(frame, f"ID: {det['car_id']} - {det['plate_text']} - {det['car_color']} - {det['direction']} - {det['car_make']}", 
        #                 (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        
        # frame = cv2.resize(frame, (1280, 720))
        # cv2.imshow('LPR System', frame)
        # if cv2.waitKey(1) & 0xFF == ord('q'):
        #     logger.info("User requested exit")
        #     break
    
    cap.release()
    cv2.destroyAllWindows()
    logger.info("LPR system shutdown complete")

if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""
Space Station Safety Object Detection - Prediction Script
Duality AI Hackathon 2025

This script performs inference using the trained YOLO model for detecting safety objects.
"""

import os
import sys
import cv2
import torch
import argparse
import numpy as np
from pathlib import Path
from ultralytics import YOLO
import matplotlib.pyplot as plt
from datetime import datetime
import json

class SafetyDetector:
    def __init__(self, model_path, confidence_threshold=0.4, device='auto'):
        """Initialize the safety detector"""
        self.model = YOLO(model_path)
        self.confidence_threshold = confidence_threshold
        self.device = device

        # Class names
        self.class_names = {
            0: 'OxygenTank',
            1: 'NitrogenTank', 
            2: 'FirstAidBox',
            3: 'FireAlarm',
            4: 'SafetySwitchPanel',
            5: 'EmergencyPhone',
            6: 'FireExtinguisher'
        }

        # Colors for visualization (BGR format)
        self.colors = {
            0: (255, 0, 0),     # Blue for OxygenTank
            1: (0, 255, 0),     # Green for NitrogenTank
            2: (0, 0, 255),     # Red for FirstAidBox
            3: (255, 255, 0),   # Cyan for FireAlarm
            4: (255, 0, 255),   # Magenta for SafetySwitchPanel
            5: (0, 255, 255),   # Yellow for EmergencyPhone
            6: (128, 0, 128)    # Purple for FireExtinguisher
        }

    def predict_image(self, image_path, save_path=None):
        """Predict objects in a single image"""
        # Load image
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"Error: Could not load image {image_path}")
            return None

        # Run prediction
        results = self.model(image, conf=self.confidence_threshold)

        # Process results
        detections = []
        annotated_image = image.copy()

        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    # Extract box information
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    confidence = box.conf[0].cpu().numpy()
                    class_id = int(box.cls[0].cpu().numpy())

                    # Store detection
                    detection = {
                        'class_id': class_id,
                        'class_name': self.class_names[class_id],
                        'confidence': float(confidence),
                        'bbox': [int(x1), int(y1), int(x2), int(y2)]
                    }
                    detections.append(detection)

                    # Draw bounding box
                    color = self.colors[class_id]
                    cv2.rectangle(annotated_image, (x1, y1), (x2, y2), color, 2)

                    # Add label
                    label = f"{self.class_names[class_id]}: {confidence:.2f}"
                    label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                    cv2.rectangle(annotated_image, (x1, y1 - label_size[1] - 10), 
                                (x1 + label_size[0], y1), color, -1)
                    cv2.putText(annotated_image, label, (x1, y1 - 5),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Save annotated image if requested
        if save_path:
            cv2.imwrite(str(save_path), annotated_image)
            print(f"Annotated image saved to: {save_path}")

        return detections, annotated_image

    def predict_video(self, video_path, output_path=None):
        """Predict objects in a video"""
        cap = cv2.VideoCapture(str(video_path))

        # Get video properties
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))

        # Setup video writer if output path provided
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

        all_detections = []
        frame_count = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Run prediction on frame
            results = self.model(frame, conf=self.confidence_threshold)
            frame_detections = []

            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                        confidence = box.conf[0].cpu().numpy()
                        class_id = int(box.cls[0].cpu().numpy())

                        detection = {
                            'frame': frame_count,
                            'class_id': class_id,
                            'class_name': self.class_names[class_id],
                            'confidence': float(confidence),
                            'bbox': [int(x1), int(y1), int(x2), int(y2)]
                        }
                        frame_detections.append(detection)

                        # Draw on frame
                        color = self.colors[class_id]
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        label = f"{self.class_names[class_id]}: {confidence:.2f}"
                        cv2.putText(frame, label, (x1, y1 - 10),
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            all_detections.extend(frame_detections)

            # Write frame if output specified
            if output_path:
                out.write(frame)

            frame_count += 1

            # Print progress
            if frame_count % 30 == 0:
                print(f"Processed {frame_count} frames...")

        # Cleanup
        cap.release()
        if output_path:
            out.release()
            print(f"Output video saved to: {output_path}")

        return all_detections

    def evaluate_on_test_set(self, test_data_path):
        """Evaluate model on test dataset"""
        # Run validation using ultralytics
        results = self.model.val(data=test_data_path, conf=self.confidence_threshold)
        return results

def main():
    parser = argparse.ArgumentParser(description='Predict safety objects using trained YOLO model')
    parser.add_argument('--model', type=str, required=True, help='Path to trained model')
    parser.add_argument('--source', type=str, required=True, help='Source: image, video, or directory path')
    parser.add_argument('--output', type=str, help='Output path for results')
    parser.add_argument('--conf', type=float, default=0.4, help='Confidence threshold')
    parser.add_argument('--device', type=str, default='auto', help='Device to use')
    parser.add_argument('--save-json', action='store_true', help='Save detections as JSON')

    args = parser.parse_args()

    # Initialize detector
    detector = SafetyDetector(args.model, args.conf, args.device)

    source_path = Path(args.source)

    if source_path.is_file():
        if source_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
            # Single image
            print(f"Processing image: {source_path}")
            output_path = args.output or f"result_{source_path.stem}.jpg"
            detections, annotated = detector.predict_image(source_path, output_path)

            print(f"Found {len(detections)} objects:")
            for det in detections:
                print(f"  {det['class_name']}: {det['confidence']:.3f}")

            if args.save_json:
                json_path = f"detections_{source_path.stem}.json"
                with open(json_path, 'w') as f:
                    json.dump(detections, f, indent=2)
                print(f"Detections saved to: {json_path}")

        elif source_path.suffix.lower() in ['.mp4', '.avi', '.mov']:
            # Video file
            print(f"Processing video: {source_path}")
            output_path = args.output or f"result_{source_path.stem}.mp4"
            detections = detector.predict_video(source_path, output_path)

            print(f"Processed video with {len(detections)} total detections")

            if args.save_json:
                json_path = f"video_detections_{source_path.stem}.json"
                with open(json_path, 'w') as f:
                    json.dump(detections, f, indent=2)
                print(f"Video detections saved to: {json_path}")
    else:
        print("Error: Source must be a valid file path")

if __name__ == "__main__":
    main()

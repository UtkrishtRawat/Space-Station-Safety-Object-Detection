#!/usr/bin/env python3
"""
Space Station Safety Object Detection - Evaluation Script
Duality AI Hackathon 2025

This script evaluates the trained model and generates performance metrics and visualizations.
"""

import os
import sys
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from ultralytics import YOLO
import torch
from sklearn.metrics import confusion_matrix, classification_report
import pandas as pd
from datetime import datetime

class ModelEvaluator:
    def __init__(self, model_path, config_path):
        """Initialize model evaluator"""
        self.model = YOLO(model_path)
        self.config_path = config_path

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

        self.results_dir = Path('./results')
        self.results_dir.mkdir(exist_ok=True)

    def run_validation(self, conf_threshold=0.4):
        """Run model validation and get metrics"""
        print("Running model validation...")

        # Validate model
        results = self.model.val(data=self.config_path, conf=conf_threshold)

        # Extract metrics
        metrics = {
            'mAP50': results.box.map50,
            'mAP50_95': results.box.map,
            'precision': results.box.p,
            'recall': results.box.r,
            'f1_score': results.box.f1
        }

        return results, metrics

    def create_confusion_matrix(self, results, save_path=None):
        """Create and save confusion matrix visualization"""
        print("Generating confusion matrix...")

        # Get confusion matrix from results
        if hasattr(results, 'confusion_matrix') and results.confusion_matrix is not None:
            cm = results.confusion_matrix.matrix
        else:
            print("Warning: Confusion matrix not available in results")
            return None

        # Create figure
        plt.figure(figsize=(10, 8))

        # Create heatmap
        class_labels = list(self.class_names.values())
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=class_labels, yticklabels=class_labels)

        plt.title('Confusion Matrix - Space Station Safety Detection', fontsize=16)
        plt.xlabel('Predicted', fontsize=12)
        plt.ylabel('True', fontsize=12)
        plt.xticks(rotation=45)
        plt.yticks(rotation=0)
        plt.tight_layout()

        # Save plot
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Confusion matrix saved to: {save_path}")

        return cm

    def create_performance_plots(self, metrics, save_dir=None):
        """Create performance visualization plots"""
        print("Creating performance plots...")

        if save_dir:
            save_dir = Path(save_dir)
            save_dir.mkdir(exist_ok=True)

        # 1. mAP Score Plot
        plt.figure(figsize=(12, 4))

        plt.subplot(1, 3, 1)
        mAP_scores = [metrics['mAP50'], metrics['mAP50_95']]
        mAP_labels = ['mAP@0.5', 'mAP@0.5:0.95']
        bars = plt.bar(mAP_labels, mAP_scores, color=['#2E86AB', '#A23B72'])
        plt.title('Mean Average Precision (mAP)', fontweight='bold')
        plt.ylabel('Score')
        plt.ylim(0, 1.0)

        # Add value labels on bars
        for bar, score in zip(bars, mAP_scores):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{score:.3f}', ha='center', va='bottom', fontweight='bold')

        # 2. Precision, Recall, F1 by Class
        plt.subplot(1, 3, 2)
        if hasattr(metrics['precision'], '__len__'):
            x = np.arange(len(self.class_names))
            width = 0.25

            plt.bar(x - width, metrics['precision'][:len(self.class_names)], width, 
                   label='Precision', color='#F18F01', alpha=0.8)
            plt.bar(x, metrics['recall'][:len(self.class_names)], width,
                   label='Recall', color='#C73E1D', alpha=0.8)
            plt.bar(x + width, metrics['f1_score'][:len(self.class_names)], width,
                   label='F1-Score', color='#2E86AB', alpha=0.8)

            plt.title('Performance by Class', fontweight='bold')
            plt.xlabel('Classes')
            plt.ylabel('Score')
            plt.xticks(x, [name for name in self.class_names.values()], rotation=45)
            plt.legend()
            plt.ylim(0, 1.0)

        # 3. Overall Performance Metrics
        plt.subplot(1, 3, 3)
        overall_precision = np.mean(metrics['precision']) if hasattr(metrics['precision'], '__len__') else metrics['precision']
        overall_recall = np.mean(metrics['recall']) if hasattr(metrics['recall'], '__len__') else metrics['recall']  
        overall_f1 = np.mean(metrics['f1_score']) if hasattr(metrics['f1_score'], '__len__') else metrics['f1_score']

        overall_metrics = [overall_precision, overall_recall, overall_f1, metrics['mAP50']]
        metric_names = ['Precision', 'Recall', 'F1-Score', 'mAP@0.5']
        colors = ['#F18F01', '#C73E1D', '#2E86AB', '#A23B72']

        bars = plt.bar(metric_names, overall_metrics, color=colors, alpha=0.8)
        plt.title('Overall Performance', fontweight='bold')
        plt.ylabel('Score')
        plt.ylim(0, 1.0)
        plt.xticks(rotation=45)

        # Add value labels
        for bar, score in zip(bars, overall_metrics):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{score:.3f}', ha='center', va='bottom', fontweight='bold')

        plt.tight_layout()

        if save_dir:
            plt.savefig(save_dir / 'performance_metrics.png', dpi=300, bbox_inches='tight')
            print(f"Performance plots saved to: {save_dir / 'performance_metrics.png'}")

        return plt.gcf()

    def analyze_failure_cases(self, test_images_dir, conf_threshold=0.4, save_path=None):
        """Analyze failure cases and create report"""
        print("Analyzing failure cases...")

        failure_cases = []
        test_path = Path(test_images_dir)

        if not test_path.exists():
            print(f"Test directory not found: {test_path}")
            return failure_cases

        # Get test images
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        test_images = []
        for ext in image_extensions:
            test_images.extend(test_path.glob(f'*{ext}'))

        print(f"Found {len(test_images)} test images")

        # Analyze each image
        for img_path in test_images[:10]:  # Limit to first 10 for demo
            results = self.model(str(img_path), conf=conf_threshold)

            # Check if any objects detected
            detected_objects = []
            if results[0].boxes is not None:
                for box in results[0].boxes:
                    class_id = int(box.cls[0])
                    confidence = float(box.conf[0])
                    detected_objects.append({
                        'class_name': self.class_names[class_id],
                        'confidence': confidence
                    })

            # For demo purposes, consider low confidence detections as potential failures
            low_conf_detections = [obj for obj in detected_objects if obj['confidence'] < 0.6]
            if low_conf_detections or len(detected_objects) == 0:
                failure_case = {
                    'image_path': str(img_path),
                    'detected_objects': detected_objects,
                    'low_confidence_detections': low_conf_detections,
                    'no_detection': len(detected_objects) == 0
                }
                failure_cases.append(failure_case)

        # Save failure analysis
        if save_path:
            with open(save_path, 'w') as f:
                json.dump(failure_cases, f, indent=2)
            print(f"Failure analysis saved to: {save_path}")

        return failure_cases

    def generate_report(self, results, metrics, confusion_matrix, failure_cases):
        """Generate comprehensive evaluation report"""
        print("Generating evaluation report...")

        report = {
            'evaluation_date': datetime.now().isoformat(),
            'model_performance': {
                'mAP_50': float(metrics['mAP50']),
                'mAP_50_95': float(metrics['mAP50_95']),
                'overall_precision': float(np.mean(metrics['precision'])) if hasattr(metrics['precision'], '__len__') else float(metrics['precision']),
                'overall_recall': float(np.mean(metrics['recall'])) if hasattr(metrics['recall'], '__len__') else float(metrics['recall']),
                'overall_f1': float(np.mean(metrics['f1_score'])) if hasattr(metrics['f1_score'], '__len__') else float(metrics['f1_score'])
            },
            'class_performance': {},
            'failure_analysis': {
                'total_failure_cases': len(failure_cases),
                'common_issues': []
            }
        }

        # Add per-class performance
        for i, class_name in self.class_names.items():
            if hasattr(metrics['precision'], '__len__') and i < len(metrics['precision']):
                report['class_performance'][class_name] = {
                    'precision': float(metrics['precision'][i]),
                    'recall': float(metrics['recall'][i]),
                    'f1_score': float(metrics['f1_score'][i])
                }

        # Analyze failure patterns
        low_conf_count = sum(1 for case in failure_cases if case['low_confidence_detections'])
        no_detection_count = sum(1 for case in failure_cases if case['no_detection'])

        report['failure_analysis']['common_issues'] = [
            f"Low confidence detections: {low_conf_count}",
            f"No detections: {no_detection_count}"
        ]

        # Save report
        report_path = self.results_dir / 'evaluation_report.json'
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)

        print(f"Evaluation report saved to: {report_path}")
        return report

def main():
    import argparse

    parser = argparse.ArgumentParser(description='Evaluate trained YOLO model')
    parser.add_argument('--model', type=str, required=True, help='Path to trained model')
    parser.add_argument('--config', type=str, default='config.yaml', help='Path to config file')
    parser.add_argument('--test-images', type=str, help='Path to test images directory')
    parser.add_argument('--conf', type=float, default=0.4, help='Confidence threshold')
    parser.add_argument('--output-dir', type=str, default='./results', help='Output directory for results')

    args = parser.parse_args()

    # Initialize evaluator
    evaluator = ModelEvaluator(args.model, args.config)

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)

    # Run evaluation
    print("Starting model evaluation...")

    # 1. Run validation
    results, metrics = evaluator.run_validation(args.conf)

    # 2. Create confusion matrix
    cm = evaluator.create_confusion_matrix(results, output_dir / 'confusion_matrix.png')

    # 3. Create performance plots
    evaluator.create_performance_plots(metrics, output_dir)

    # 4. Analyze failure cases if test images provided
    failure_cases = []
    if args.test_images:
        failure_cases = evaluator.analyze_failure_cases(
            args.test_images, args.conf, output_dir / 'failure_analysis.json')

    # 5. Generate comprehensive report
    report = evaluator.generate_report(results, metrics, cm, failure_cases)

    # Print summary
    print("\n" + "="*60)
    print("EVALUATION SUMMARY")
    print("="*60)
    print(f"mAP@0.5: {metrics['mAP50']:.3f}")
    print(f"mAP@0.5:0.95: {metrics['mAP50_95']:.3f}")
    print(f"Overall Precision: {np.mean(metrics['precision']) if hasattr(metrics['precision'], '__len__') else metrics['precision']:.3f}")
    print(f"Overall Recall: {np.mean(metrics['recall']) if hasattr(metrics['recall'], '__len__') else metrics['recall']:.3f}")
    print(f"Overall F1-Score: {np.mean(metrics['f1_score']) if hasattr(metrics['f1_score'], '__len__') else metrics['f1_score']:.3f}")
    print(f"\nResults saved to: {output_dir}")
    print("="*60)

if __name__ == "__main__":
    main()

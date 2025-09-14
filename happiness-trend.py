# -*- coding: utf-8 -*-
"""
Created on Mon Dec  9 11:49:34 2024

@author: VISHNUKT
"""

from transformers import AutoModelForAudioClassification
import librosa, torch
import os
import soundfile as sf
import numpy as np
import matplotlib.pyplot as plt

def get_emotion_group(emotion):
    """Categorize emotions into groups"""
    emotion = emotion.lower()
    if emotion == "happy":
        return "positive"
    elif emotion == "neutral":
        return "neutral"
    elif emotion == "surprise":
        return "undefined"
    else:  # disgust, contempt, fear, angry, sad
        return "negative"

def calculate_aps_score(emotion, probability):
    """Calculate Agent Performance Score (0-10)"""
    if emotion == "happy":
        return 10 if probability > 0.5 else 9
    elif emotion == "neutral":
        return 8 if probability > 0.5 else 7
    elif emotion == "fear":
        return 6 if probability > 0.5 else 5
    elif emotion == "sad":
        return 4 if probability > 0.5 else 3
    elif emotion in ["angry", "contempt", "disgust"]:
        return 2 if probability > 0.5 else 1
    else:  # surprise or undefined
        return 5

# Load model and configure parameters
model = AutoModelForAudioClassification.from_pretrained(
    "3loi/SER-Odyssey-Baseline-WavLM-Categorical-Attributes", 
    trust_remote_code=True
)
mean = model.config.mean
std = model.config.std
audio_dir = "segmented_audio"
min_length = 8000
results = []
happy_emotions = []  # Array to store happy emotion data

# Process audio files
for filename in os.listdir(audio_dir):
    audio_path = os.path.join(audio_dir, filename)
    raw_wav, sr = librosa.load(audio_path, sr=model.config.sampling_rate)
    duration = len(raw_wav) / sr
    
    if len(raw_wav) < min_length:
        print(f"Skipping {filename}: audio too short")
        continue
    
    norm_wav = (raw_wav - mean) / (std + 0.000001)
    mask = torch.ones(1, len(norm_wav))
    wavs = torch.tensor(norm_wav).unsqueeze(0)
    
    with torch.no_grad():
        pred = model(wavs, mask)
    
    probabilities = torch.nn.functional.softmax(pred, dim=1)
    top_pred = torch.argmax(pred, dim=1)
    pred_label = model.config.id2label[top_pred.item()]
    pred_prob = probabilities[0][top_pred].item()
    
    aps_score = calculate_aps_score(pred_label.lower(), pred_prob)
    emotion_group = get_emotion_group(pred_label)
    
    result = {
        'filename': filename,
        'duration': round(duration, 2),
        'emotion': pred_label,
        'probability': round(pred_prob * 100, 2),
        'aps_score': aps_score,
        'group': emotion_group
    }
    results.append(result)
    
    # Store happy emotion data
    if pred_label.lower() == "happy":
        happy_emotions.append({
            'segment_number': len(results),
            'probability': result['probability'],
            'filename': filename
        })
    
    print(f"Processed {filename}:")
    print(f"  - Duration: {result['duration']} seconds")
    print(f"  - Predicted Emotion: {result['emotion']}")
    print(f"  - Confidence: {result['probability']}%")
    print(f"  - Agent Performance Score: {result['aps_score']}/10")
    print(f"  - Emotion Group: {result['group']}")

if results:
    # Calculate metrics and save results as before...
    # [Previous metrics calculation code remains unchanged]
    
    # Visualize happy emotions
    if happy_emotions:
        plt.figure(figsize=(12, 6))
        segment_numbers = [h['segment_number'] for h in happy_emotions]
        probabilities = [h['probability'] for h in happy_emotions]
        
        plt.plot(segment_numbers, probabilities, 'b-o', linewidth=2, markersize=8)
        plt.title('Happy Emotion Detection Across Segments')
        plt.xlabel('Segment Number')
        plt.ylabel('Confidence (%)')
        plt.grid(True)
        
        # Add labels for each point
        for i, happy in enumerate(happy_emotions):
            plt.annotate(f"File: {os.path.basename(happy['filename'])}\n{happy['probability']}%",
                        (segment_numbers[i], probabilities[i]),
                        textcoords="offset points",
                        xytext=(0,10),
                        ha='center')
        
        plt.tight_layout()
        plt.savefig('happy_emotions_graph.png')
        plt.close()
        
        print("\nHappy Emotion Segments:")
        for happy in happy_emotions:
            print(f"Segment {happy['segment_number']}: {happy['probability']}% confidence ({happy['filename']})")
        
        print("\nVisualization saved as 'happy_emotions_graph.png'")

print(f"\nResults saved to 'emotions.txt' and 'score.txt'")
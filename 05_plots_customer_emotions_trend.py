# for this code to get executed, segemntation should be already done.

import os
import librosa
import torch
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from transformers import AutoModelForAudioClassification

print("Loading model...")
# Load model and configure parameters
model = AutoModelForAudioClassification.from_pretrained(
    "3loi/SER-Odyssey-Baseline-WavLM-Categorical-Attributes", 
    trust_remote_code=True
)

# Configuration
mean = model.config.mean
std = model.config.std
min_length = 8000

def predict_emotions(audio_path):
    """Predict emotions for a single audio file"""
    try:
        # Load audio
        raw_wav, sr = librosa.load(audio_path, sr=model.config.sampling_rate)
        
        # Skip if audio is too short
        if len(raw_wav) < min_length:
            print(f"Skipping {os.path.basename(audio_path)}: audio too short")
            return None
        
        # Normalize audio
        norm_wav = (raw_wav - mean) / (std + 0.000001)
        mask = torch.ones(1, len(norm_wav))
        wavs = torch.tensor(norm_wav).unsqueeze(0)
        
        # Predict emotions
        with torch.no_grad():
            pred = model(wavs, mask)
        
        # Get probabilities
        probabilities = torch.nn.functional.softmax(pred, dim=1)
        emotion_probs = probabilities.squeeze().numpy()
        
        # Create emotion dictionary
        emotion_dict = {
            model.config.id2label[i]: prob 
            for i, prob in enumerate(emotion_probs)
        }
        
        return emotion_dict
    
    except Exception as e:
        print(f"Error processing {audio_path}: {str(e)}")
        return None

def get_emotion_score(emotion, probability):
    """Convert emotion and probability to numerical score"""
    if emotion in  ["Happy", "Surprise"]:
        return 10 if probability > 0.5 else 9
    elif emotion == "Neutral":
        return 8 if probability > 0.5 else 7
    elif emotion == "Fear":
        return 6 if probability > 0.5 else 5
    elif emotion == "Sad":
        return 4 if probability > 0.5 else 3
    elif emotion in ["Angry", "Contempt", "Disgust"]:
        return 2 if probability > 0.5 else 1
    else:  # Surprise or undefined
        return 5

def get_emotion_category(emotion):
    """Convert emotion to category"""
    if emotion == "Happy" or emotion == "Surprise":
        return "Positive"
    elif emotion == "Neutral" or emotion == "Fear":
        return "Neutral"
    else:  # Disgust, Contempt, Fear, Angry, Sad
        return "Negative"

def analyze_call_emotions(audio_dir):
    """Analyze and visualize customer emotion journey"""
    print("\n=== Starting Analysis ===")
    
    # Check directory
    if not os.path.exists(audio_dir):
        print(f"Error: Directory {audio_dir} does not exist")
        return
    
    # Collect predictions
    emotion_predictions = []
    files = sorted(os.listdir(audio_dir))
    print(f"Found {len(files)} files in directory")
    
    for filename in sorted(os.listdir(audio_dir)):
        print(f"Processing: {filename}")
        audio_path = os.path.join(audio_dir, filename)
        prediction = predict_emotions(audio_path)
        
        if prediction is not None:
            emotion_predictions.append(prediction)
            print("Processed successfully")
    
    if not emotion_predictions:
        print("No valid predictions found")
        return
    
    print(f"Successfully processed {len(emotion_predictions)} files")
    
    # Process predictions
    segments = range(len(emotion_predictions))
    dominant_emotions = []
    emotion_scores = []
    categories = []
    
    for pred in emotion_predictions:
        # Get dominant emotion
        dominant_emotion = max(pred.items(), key=lambda x: x[1])
        dominant_emotions.append(dominant_emotion[0])
        
        # Calculate score and category
        score = get_emotion_score(dominant_emotion[0], dominant_emotion[1])
        category = get_emotion_category(dominant_emotion[0])
        
        emotion_scores.append(score)
        categories.append(category)
    
    # Create visualizations
    print("\nGenerating visualizations...")
    
    # First set of visualizations
    plt.figure(figsize=(20, 15))
    
    # Plot 1: Raw Emotion Probabilities
    plt.subplot(3, 1, 1)
    for emotion in emotion_predictions[0].keys():
        values = [pred[emotion] for pred in emotion_predictions]
        plt.plot(segments, values, marker='o', label=emotion)
    
    plt.title('Raw Emotion Probabilities Over Time')
    plt.xlabel('Segment Number')
    plt.ylabel('Probability')
    plt.legend(bbox_to_anchor=(1.05, 1))
    plt.grid(True)
    
    # Plot 2: Emotion Scores
    plt.subplot(3, 1, 2)
    plt.plot(segments, emotion_scores, marker='o', linewidth=2, color='blue')
    plt.title('Emotion Label Timeline')
    plt.xlabel('Segment Number')
    plt.ylabel('Score')
    plt.grid(True)
    
    # Add score regions
    score_ranges = [(9, 10, 'Happy or surprised'), (7, 8, 'Neutral'), 
                   (5, 6, 'Fear'), (3, 4, 'Sad'), 
                   (1, 2, 'Angry/Contempt/Disgust')]
    
    for score_min, score_max, label in score_ranges:
        plt.axhspan(score_min, score_max, alpha=0.1)
        plt.text(-0.5, (score_min + score_max) / 2, label)
    
    # Plot 3: Emotion Categories
    plt.subplot(3, 1, 3)
    category_colors = {
        'Positive': '#2ecc71',
        'Neutral': '#95a5a6',
        'Negative': '#e74c3c'
    }
    
    category_values = [list(category_colors.keys()).index(cat) for cat in categories]
    plt.plot(segments, category_values, marker='o', linewidth=2, color='purple')
    
    plt.title('Emotion Category Timeline')
    plt.xlabel('Segment Number')
    plt.yticks(range(len(category_colors)), category_colors.keys())
    plt.grid(True)
    
    # Add category backgrounds
    for i, cat in enumerate(category_colors.keys()):
        plt.axhspan(i-0.5, i+0.5, alpha=0.1, color=category_colors[cat])
    
    # Add statistics
    category_stats = {cat: categories.count(cat) / len(categories) * 100 
                     for cat in set(categories)}
    stats_text = "Emotion Distribution:\n" + "\n".join(
        f"{cat}: {pct:.1f}%" for cat, pct in category_stats.items()
    )
    
    plt.figtext(0.02, 0.02, stats_text, fontsize=10,
                bbox=dict(facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    plt.show()
    
    print("Analysis completed successfully")

if __name__ == "__main__":
    # Set the directory containing your audio segments
    audio_directory = "segmented_audio"  # Change this to your audio directory path
    
    # Run the analysis
    analyze_call_emotions(audio_directory)
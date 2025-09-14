# -*- coding: utf-8 -*-
"""
Created on Tue Nov  5 12:07:45 2024

@author: VISHNUKT
"""

import os
from pyannote.audio import Pipeline
from pydub import AudioSegment
from huggingface_hub import login

# Create the 'VAD' directory if it doesn't exist
os.makedirs('segmented_audio', exist_ok=True)

# Clear the 'VAD' directory if it is not empty
for file in os.listdir('segmented_audio'):
    file_path = os.path.join('segmented_audio', file)
    if os.path.isfile(file_path):
        os.unlink(file_path)

# Log in with access token
login(token=HF_TOKEN)

# Instantiate the pretrained voice activity detection pipeline
pipeline = Pipeline.from_pretrained("pyannote/voice-activity-detection", use_auth_token=True)

audio_path = "left_channel.wav"
# Load the audio file
audio = AudioSegment.from_wav(audio_path)

# Apply the pipeline to the audio file
output = pipeline(audio_path)

# Iterate over the detected speech segments and save them in the 'VAD' folder
for i, speech in enumerate(output.get_timeline().support()):
    start = speech.start * 1000  # Convert to milliseconds
    end = speech.end * 1000  # Convert to milliseconds
    segment = audio[start:end]
    segment.export(f"segmented_audio/speech_segment_{i}.wav", format="wav")

print("Speech segments have been saved in the 'segmented_audio' folder.")



def calculate_total_segment_duration(segments_folder='segmented_audio'):
    """
    Calculate the total duration of audio segments in the specified folder.
    
    Args:
        segments_folder (str, optional): Path to the folder containing audio segments. 
                                         Defaults to 'segmented_audio'.
    
    Returns:
        float: Total duration of audio segments in seconds.
    """
    total_duration = 0.0
    
    # Check if the folder exists
    if not os.path.exists(segments_folder):
        raise ValueError(f"Folder {segments_folder} does not exist.")
    
    # Iterate through all files in the folder
    for filename in os.listdir(segments_folder):
        # Check if the file is a wav file
        if filename.endswith('.wav'):
            file_path = os.path.join(segments_folder, filename)
            
            # Load the audio segment
            audio_segment = AudioSegment.from_wav(file_path)
            
            # Add the duration to total (converted to seconds)
            total_duration += len(audio_segment) / 1000.0
    
    return total_duration
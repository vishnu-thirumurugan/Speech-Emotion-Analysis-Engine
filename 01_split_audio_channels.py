# -*- coding: utf-8 -*-
"""
Created on Tue Nov  5 12:11:15 2024

@author: VISHNUKT
"""

import os
from pydub import AudioSegment

# Define file paths
left_channel_path = "left_channel.wav"
right_channel_path = "right_channel.wav"

# Remove existing left and right channel files if they exist
if os.path.exists(left_channel_path):
    os.remove(left_channel_path)
if os.path.exists(right_channel_path):
    os.remove(right_channel_path)

# Load the stereo audio file
audio = AudioSegment.from_wav("audio2.wav")

# Split the stereo audio into left and right channels
left_channel = audio.split_to_mono()[0]
right_channel = audio.split_to_mono()[1]

# Export the left and right channels as separate mono WAV files
left_channel.export(left_channel_path, format="wav")
right_channel.export(right_channel_path, format="wav")

print("Left and right channels have been saved as 'left_channel.wav' and 'right_channel.wav'.")

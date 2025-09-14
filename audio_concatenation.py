# -*- coding: utf-8 -*-
"""
Created on Wed Nov 13 15:14:02 2024

@author: VISHNUKT
"""

import os
from pydub import AudioSegment

def concatenate_speaker_segments(input_dir='segmented_audio', output_dir='concatenated_audio'):
    ''' Concatenate audio segments based on speaker number '''
    # Ensure the output directory exists
    os.makedirs(output_dir, exist_ok=True)

    # Check if the output directory is empty
    if os.listdir(output_dir):
        # Clear the directory if it is not empty
        for file in os.listdir(output_dir):
            file_path = os.path.join(output_dir, file)
            if os.path.isfile(file_path):
                os.unlink(file_path)
            elif os.path.isdir(file_path):
                os.rmdir(file_path)
        print(f"The directory '{output_dir}' was not empty and has been cleared.")

    # Dictionary to hold segments for each speaker
    speaker_segments = {}

    # Iterate over the files in the input directory
    for file_name in os.listdir(input_dir):
        if file_name.endswith('.mp3'):
            # Extract speaker number from the file name
            speaker_number = file_name.split('_')[1].replace('SPEAKER', '')

            # Load the audio segment
            segment = AudioSegment.from_file(os.path.join(input_dir, file_name))

            # Append the segment to the corresponding speaker's list
            if speaker_number not in speaker_segments:
                speaker_segments[speaker_number] = segment
            else:
                speaker_segments[speaker_number] += segment

    # Export concatenated segments for each speaker
    for speaker_number, concatenated_segment in speaker_segments.items():
        output_file = os.path.join(output_dir, f"SPEAKER{speaker_number}.mp3")
        concatenated_segment.export(output_file, format="mp3")
        print(f"Exported {output_file}")

# Example usage
concatenate_speaker_segments()

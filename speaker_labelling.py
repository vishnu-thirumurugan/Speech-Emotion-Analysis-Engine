# -*- coding: utf-8 -*-
"""
Created on Mon Oct 21 16:38:15 2024

@author: VISHNUKT
"""
import speaker_diarization_functions

from pyannote.audio import Pipeline

# log in with access token
from huggingface_hub import login
login(token=HF_TOKEN) # i have given the write access
    
# creating pipeline for speaker diarization
import os
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
diarization_pipeline = Pipeline.from_pretrained('pyannote/speaker-diarization-3.1', use_auth_token = True)


from pyannote.audio.pipelines.utils.hook import ProgressHook

audio_path = "right_channel.wav"

# hook function is similar to tqdm
# it helps to keep track of the progress
with ProgressHook() as hook:
    diarization = diarization_pipeline(audio_path,hook = hook)
    
diarization

# embedding refers to a representation of a speaker's voice characteristics in a high-dimensional space, typically used to differentiate between different speakers in an audio recording



# Finding out the speaker utterances
for turn, _, speaker in diarization.itertracks(yield_label = True):
    print(turn.start)
    print(turn.end)
    print(speaker)
    print('\n\n')
    

# calling function from another file
segments = speaker_diarization_functions.consolidate_speaker_segments(diarization)

segments

speaker_diarization_functions.split_audio_segments(audio_path, segments)
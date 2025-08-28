import streamlit as st
import librosa
import numpy as np
from scipy.spatial.distance import cdist
import tempfile

def extract_mfcc(file, sr=16000):
    y, _ = librosa.load(file, sr=sr)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    return mfcc, y

def match_count(ref_mfcc, full_mfcc, threshold=70):
    win_len = ref_mfcc.shape[1]
    hop = win_len // 2
    count = 0
    matches = []

    for i in range(0, full_mfcc.shape[1] - win_len, hop):
        seg = full_mfcc[:, i:i+win_len]
        if seg.shape[1] != win_len:
            continue
        dist = np.mean(cdist(ref_mfcc.T, seg.T))
        if dist < threshold:
            count += 1
            matches.append(i)
    return count, matches

st.title("🔍 Audio Phrase Detector")

st.markdown("""
Upload a **short reference phrase** (e.g. "Maula Mere") and a **long audio** (e.g. a song), and this tool will tell you how many times the phrase appears.
""")

ref_file = st.file_uploader("Upload Short Reference Clip", type=["mp3", "wav"])
full_file = st.file_uploader("Upload Full Audio File", type=["mp3", "wav"])

if ref_file and full_file:
    with tempfile.NamedTemporaryFile(delete=False) as ref_tmp, tempfile.NamedTemporaryFile(delete=False) as full_tmp:
        ref_tmp.write(ref_file.read())
        full_tmp.write(full_file.read())

        st.success("Files uploaded. Extracting features...")

        ref_mfcc, ref_audio = extract_mfcc(ref_tmp.name)
        full_mfcc, full_audio = extract_mfcc(full_tmp.name)

        count, matches = match_count(ref_mfcc, full_mfcc)

        st.markdown(f"### ✅ Phrase Found: **{count}** times")

        if count > 0:
            timestamps = [round((m * 512) / 16000, 2) for m in matches]
            st.markdown("**Timestamps (approx seconds):**")
            st.write(timestamps)

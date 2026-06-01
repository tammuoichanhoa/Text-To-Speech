1. Tải 10–15 video từ:
VTV
HTV
TRT Huế

2. Tách audio bằng ffmpeg.

3. Chạy WhisperX.

4. Dùng script cắt thành các đoạn 5–15 giây.
Lọc ra:
25 nam
25 nữ
đủ 3 miền

5. Review transcript thủ công.

---

## Bước 3 (đã triển khai): WhisperX auto transcript + timestamp

Chạy:

```bash
pip install -U whisperx
python3 whisperx_transcribe.py --audio-dir downloads/audio --out downloads/transcripts --language vi
```

Output (theo cây thư mục audio):
- `downloads/transcripts/**/<audio>.whisperx.json` (segments + word timestamps)
- `downloads/transcripts/**/<audio>.txt` (transcript thuần)
- `downloads/transcripts/**/<audio>.segments.tsv` (start/end/text)
- `downloads/transcripts/**/<audio>.vtt`, `downloads/transcripts/**/<audio>.srt`

---

## Bước 4 (gợi ý triển khai): Cắt clip 5–15s + tạo manifest để lọc

Mục tiêu:
- Từ `*.whisperx.json` (timestamp) cắt ra các clip WAV 5–15 giây.
- Tạo `manifest.tsv` để bạn nghe/label thủ công rồi lọc đủ `25 nam / 25 nữ / 3 miền`.

Script: `cut_segments.py`

Chạy (mặc định min=5s, max=15s, gap<=0.7s sẽ ghép segment liền nhau):

```bash
python3 cut_segments.py --transcripts-dir downloads/transcripts --out-dir downloads/clips
```

Nếu muốn cắt ngẫu nhiên:

```bash
# mỗi file audio lấy tối đa N clip
python3 cut_segments.py --transcripts-dir downloads/transcripts --out-dir downloads/clips --max-clips-per-audio 10 --seed 42

# hoặc lấy tổng tối đa K clip trên toàn bộ dataset
python3 cut_segments.py --transcripts-dir downloads/transcripts --out-dir downloads/clips --max-total-clips 500 --seed 42
```

Output:
- `downloads/clips/audio/**/<audio>__0001_<startms>-<endms>.wav`
- `downloads/clips/manifest.tsv` (cột `gender`, `region` để trống cho bạn điền)

Tip:
- Nếu muốn có cột `speaker` ổn hơn (để tránh lẫn nhiều người trong 1 clip), chạy bước 3 với diarization:
  `python3 whisperx_transcribe.py --audio-dir downloads/audio --out downloads/transcripts --language vi --diarize`
  (cần `HF_TOKEN`).

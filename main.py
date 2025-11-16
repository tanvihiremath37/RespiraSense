import struct, time, collections, csv, threading, socket, io
from datetime import datetime

import numpy as np
import serial
from scipy.signal import firwin, lfilter, iirnotch
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
from matplotlib.figure import Figure
from flask import Flask, jsonify, send_file, render_template_string
from flask_cors import CORS



# ---------------- User Config ----------------
PORT = 'COM7'
BAUD = 230400
FS = 4000
FRAME = 256
SYNC1, SYNC2 = 0xAA, 0x55

LM393_GAIN = 60.0
USE_NOTCH = True
NOTCH_FREQ = 50.0
Q_NOTCH = 30.0
GOERTZEL_TARGET = 500.0

# ---------------- DSP filters ----------------
FIR_TAPS = 255
bp = firwin(numtaps=FIR_TAPS, cutoff=[100, 1500], pass_zero=False, fs=FS)
z_bp = np.zeros(len(bp) - 1)

if USE_NOTCH:
    b_notch, a_notch = iirnotch(w0=NOTCH_FREQ / (FS / 2), Q=Q_NOTCH)
    z_notch = np.zeros(max(len(a_notch), len(b_notch)) - 1)
else:
    b_notch = a_notch = None
    z_notch = None

# ---------------- Buffers & Logging ----------------
ring = collections.deque(maxlen=FS * 8)

csv_filename = "lung_data_log.csv"
csv_header = [
    "Timestamp", "BreathingRate_BPM", "RMS", "WheezeIndex", "WheezeFreq_Hz",
    "GoertzelPower_500Hz", "CrackleIndex", "CoughDetected",
    "Temperature_C", "Humidity_%"
]

csv_file = open(csv_filename, "a", newline="")
csv_writer = csv.writer(csv_file)
if csv_file.tell() == 0:
    csv_writer.writerow(csv_header)

latest_data = {"timestamp": None}

# ---------------- Flask App ----------------
app = Flask(__name__)
CORS(app)
# ---------------- Dashboard HTML ----------------
DASHBOARD_HTML = """
<!DOCTYPE html>
<html>
<head>
  <title>Lung Health Dashboard</title>
  <meta name="viewport" content="width=device-width, initial-scale=1">

  <style>
    body {
      font-family: 'Segoe UI', sans-serif;
      background: #0A1A33; /* deep navy */
      color: white;
      margin: 0;
      padding: 0;
    }

    .header {
      background: #0F2347; 
      color: white;
      padding: 22px;
      text-align: center;
      font-size: 26px;
      font-weight: 600;
      letter-spacing: 1px;
      border-bottom: 3px solid #284A78;
    }

    .container {
      padding: 20px;
      max-width: 920px;
      margin: auto;
    }

    /* CARD COMPONENT — BUBBLE STYLING */
    .card {
      background: #ffffff;
      color: #0A1A33;
      padding: 20px;
      margin-bottom: 18px;
      border-radius: 18px;
      box-shadow: 0px 6px 16px rgba(0,0,0,0.3);
      border: 2px solid #274B7A;

      /* FLOAT animation */
      transition: transform 0.25s ease, box-shadow 0.25s ease;
    }

    .card:hover {
      transform: translateY(-6px);
      box-shadow: 0px 10px 24px rgba(0,0,0,0.35);
    }

    .label {
      font-size: 14px;
      color: #284A78;
      font-weight: 600;
      text-transform: uppercase;
      margin-bottom: 6px;
      letter-spacing: 0.5px;
    }

    .value {
      font-size: 30px;
      font-weight: bold;
      color: #0A1A33;
    }

    .alert-box {
      margin-top: 10px;
    }

    .alert {
      color: #B21818;
      font-weight: bold;
      padding: 6px 0;
    }

    img {
      width: 100%;
      border-radius: 14px;
      box-shadow: 0px 4px 12px rgba(0,0,0,0.4);
      margin-top: 10px;
    }

    .grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 16px;
    }

    @media (max-width: 700px) {
      .grid {
        grid-template-columns: 1fr;
      }
    }
  </style>

  <script>
    async function refreshData() {
      try {
        let response = await fetch('/data');
        let js = await response.json();

        document.getElementById('br').innerText = js.breathing_rate ?? "--";
        document.getElementById('rms').innerText = js.rms ? js.rms.toFixed(3) : "--";
        document.getElementById('widx').innerText = js.wheeze_index ? js.wheeze_index.toFixed(2) : "--";
        document.getElementById('wfreq').innerText = js.wheeze_freq ? parseInt(js.wheeze_freq) : "--";
        document.getElementById('gpow').innerText = js.goertzel_power ? js.goertzel_power.toFixed(1) : "--";
        document.getElementById('cough').innerText = js.cough ? "YES" : "NO";
        document.getElementById('temp').innerText = js.temperature ? js.temperature.toFixed(1) : "--";
        document.getElementById('hum').innerText = js.humidity ? js.humidity.toFixed(1) : "--";

        let alerts = js.anomalies || [];
        if (alerts.length === 0) {
          document.getElementById('alerts').innerHTML =
            "<div style='color:green;font-weight:700'>No anomalies ✓</div>";
        } else {
          document.getElementById('alerts').innerHTML =
            alerts.map(a => "<div class='alert'>• " + a + "</div>").join('');
        }

        document.getElementById('wf').src = "/waveform.png?" + Date.now();
        document.getElementById('sg').src = "/spectrogram.png?" + Date.now();
      } catch (err) {
        console.log(err);
      }
    }

    setInterval(refreshData, 1200);
    window.onload = refreshData;
  </script>

</head>

<body>

  <div class="header">RespiraSense Dashboard</div>

  <div class="container">

    <!-- FIRST ROW -->
    <div class="grid">
      <div class="card">
        <div class="label">Breathing Rate</div>
        <div class="value" id="br">--</div>
      </div>

      <div class="card">
        <div class="label">Signal RMS</div>
        <div class="value" id="rms">--</div>
      </div>
    </div>

    <!-- SECOND ROW -->
    <div class="grid">
      <div class="card">
        <div class="label">Wheeze Index</div>
        <div class="value">Idx: <span id="widx">--</span> | Freq: <span id="wfreq">--</span> Hz</div>
      </div>

      <div class="card">
        <div class="label">Goertzel Energy @500 Hz</div>
        <div class="value" id="gpow">--</div>
      </div>
    </div>

    <!-- THIRD ROW -->
    <div class="grid">
      <div class="card">
        <div class="label">Cough Detection</div>
        <div class="value" id="cough">--</div>
      </div>

      <div class="card">
        <div class="label">Temp & Humidity</div>
        <div class="value"><span id="temp">--</span> °C | <span id="hum">--</span>%</div>
      </div>
    </div>

    <!-- ALERTS -->
    <div class="card">
      <div class="label">System Alerts</div>
      <div id="alerts"></div>
    </div>

    <!-- WAVEFORM -->
    <div class="card">
      <div class="label">Real-Time Breathing Waveform (2s)</div>
      <img id="wf" src="/waveform.png">
    </div>

    <!-- SPECTROGRAM -->
    <div class="card">
      <div class="label">Spectrogram (4s)</div>
      <img id="sg" src="/spectrogram.png">
    </div>

  </div>

</body>
</html>
"""

# ---------------- Flask Routes ----------------
@app.route("/")
def dashboard():
    return render_template_string(DASHBOARD_HTML)

@app.route("/data")
def get_data():
    return jsonify(latest_data)

@app.route("/waveform.png")
def waveform_png():
    show = np.array(list(ring))[-2*FS:]
    fig = Figure(figsize=(6,3))
    canvas = FigureCanvas(fig)
    ax = fig.add_subplot(111)
    if len(show)>0:
        t=np.arange(len(show))/FS
        ax.plot(t,show/(np.max(np.abs(show))+1e-9))
    fig.tight_layout()
    buf=io.BytesIO()
    canvas.print_png(buf)
    buf.seek(0)
    return send_file(buf,mimetype="image/png")

@app.route("/spectrogram.png")
def spectrogram_png():
    show=np.array(list(ring))[-4*FS:]
    fig=Figure(figsize=(6,3))
    canvas=FigureCanvas(fig)
    ax=fig.add_subplot(111)
    if len(show)>0:
        ax.specgram(show,NFFT=512,Fs=FS,noverlap=256)
        ax.set_ylim(0,1500)
    fig.tight_layout()
    buf=io.BytesIO()
    canvas.print_png(buf)
    buf.seek(0)
    return send_file(buf,mimetype="image/png")

# ---------------- Serial Reader ----------------
def read_frame(ser):
    b=ser.read(1)
    while b and b[0]!=SYNC1:
        b=ser.read(1)
    if not b: return None,None,None

    b2=ser.read(1)
    if not b2 or b2[0]!=SYNC2: return None,None,None

    raw=ser.read(FRAME*2)
    if len(raw)!=FRAME*2: return None,None,None

    arr=np.frombuffer(raw,dtype=np.uint8).astype(np.uint16).reshape(-1,2)
    vals=(arr[:,0]|(arr[:,1]<<8)).astype(np.int16)
    x=(vals-512)/512.0

    extra=ser.read(8)
    if len(extra)!=8: return None,None,None
    temp,hum=struct.unpack("<ff",extra)

    return x,temp,hum

# ---------------- DSP Functions ----------------
def compute_goertzel(x,fs,freq):
    N=len(x)
    k=int(0.5+(N*freq)/fs)
    omega=2*np.pi*k/N
    coeff=2*np.cos(omega)
    s_prev=s_prev2=0
    for smp in x:
        s=smp+coeff*s_prev-s_prev2
        s_prev2=s_prev
        s_prev=s
    return float(s_prev2*s_prev2+s_prev*s_prev-coeff*s_prev*s_prev2)

def features_on_window(win):
    y=win
    rms=float(np.sqrt(np.mean(y*y)))

    Nfft=2048
    X=np.fft.rfft(y,n=Nfft)
    f=np.fft.rfftfreq(Nfft,1/FS)
    mag=np.abs(X)

    # TRUE wheeze band
    band=(f>=300)&(f<=1000)
    if np.any(band):
        bmag=mag[band]
        widx=float(bmag.max()/(bmag.mean()+1e-12))
        wfreq=float(f[band][np.argmax(bmag)])
    else:
        widx=0.0; wfreq=0.0

    mu=np.mean(y); var=np.var(y)+1e-12
    kurt=float(np.mean((y-mu)**4)/(var**2))

    return rms,widx,wfreq,kurt

def detect_cough(win):
    abs_sig = np.abs(win)
    w = int(0.3 * FS)
    if len(abs_sig) < w:
        return False

    recent = abs_sig[-w:]

    # Compute energy
    energy_recent = recent.mean()
    energy_bg = abs_sig.mean()

    # Threshold
    if energy_recent > energy_bg * 3.5 and energy_recent > 0.15:
        return True

    return False


def compute_breath_rate(sig):
    """Stable breathing rate estimator using smoothed envelope + period tracking."""
    if len(sig) < FS * 2:
        return 0

    # Smooth envelope
    env = np.convolve(np.abs(sig), np.ones(int(0.3 * FS)) / int(0.3 * FS), mode="same")

    # Threshold = 60th percentile
    thr = np.percentile(env, 60)
    peaks = np.where((env[1:] > thr) & (env[:-1] <= thr))[0]

    # Not enough peaks = invalid estimation
    if len(peaks) < 2:
        return 0

    # Keep only peaks spaced at least 0.8 sec apart
    min_dist = int(0.8 * FS)
    clean_peaks = []
    last = -min_dist
    for p in peaks:
        if p - last >= min_dist:
            clean_peaks.append(p)
            last = p

    if len(clean_peaks) < 2:
        return 0

    # Compute average breathing period
    intervals = np.diff(clean_peaks) / FS
    avg_period = np.mean(intervals)

    # Convert to BPM
    br = 60.0 / avg_period

    # Clamp to realistic range
    br = max(10, min(br, 24))

    return int(br)

# ---------------- Matplotlib GUI ----------------
plt.figure(figsize=(10,7))
ax1=plt.subplot(2,1,1)
ax2=plt.subplot(2,1,2)
line_time,=ax1.plot([],[])
ax1.set_ylim(-1.5,1.5)
feat_text=ax1.text(0.02,0.8,"",transform=ax1.transAxes,
                   bbox=dict(facecolor='white',alpha=0.8))

def animate(_):
    global latest_data,z_bp,z_notch

    frame=read_frame(ser)
    if frame[0] is None:
        return line_time,

    x_raw,temp,hum=frame
    x=x_raw*LM393_GAIN

    y,z_bp[:]=lfilter(bp,[1.0],x,zi=z_bp)
    if USE_NOTCH:
        y,z_notch[:]=lfilter(b_notch,a_notch,y,zi=z_notch)

    ring.extend(y.tolist())

    show=np.array(list(ring))[-2*FS:]
    if len(show)>0:
        t=np.arange(len(show))/FS
        line_time.set_data(t,show/(np.max(np.abs(show))+1e-9))
        ax1.set_xlim(0,max(2.0,len(show)/FS))

    ax2.cla()
    show2=np.array(list(ring))[-4*FS:]
    if len(show2)>0:
        ax2.specgram(show2,NFFT=512,Fs=FS,noverlap=256)
    ax2.set_ylim(0,1500)

    win=np.array(list(ring))[-2*FS:]
    if len(win)<2*FS: return line_time,

    rms,widx,wfreq,kurt = features_on_window(win)
    gpow = compute_goertzel(win,FS,GOERTZEL_TARGET)
    brpm = compute_breath_rate(win)
    cough = detect_cough(win)

    anomalies=[]
    if widx>4: anomalies.append("Wheeze-like peak")
    if kurt>4: anomalies.append("Crackle-like impulses")
    if cough: anomalies.append("COUGH detected")
    if brpm!=0 and (brpm<8 or brpm>30):
        anomalies.append("Abnormal respiratory rate")

    latest_data.update({
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "breathing_rate": brpm,
        "rms": float(rms),
        "wheeze_index": float(widx),
        "wheeze_freq": float(wfreq),
        "goertzel_power": float(gpow),
        "crackle_index": float(kurt),
        "cough": bool(cough),
        "temperature": float(temp),
        "humidity": float(hum),
        "anomalies": anomalies
    })

    feat_text.set_text(
        f"BR: {brpm} bpm\n"
        f"RMS:{rms:.3f}\n"
        f"Wheeze:{widx:.2f} @ {wfreq:.0f}Hz\n"
        f"Cough:{'YES' if cough else 'No'}\n"
        f"{temp:.1f}°C | {hum:.1f}%"
    )

    csv_writer.writerow([
        latest_data["timestamp"], brpm, round(rms,4), round(widx,3),
        int(wfreq), round(gpow,2), round(kurt,3),
        "YES" if cough else "NO", round(temp,1), round(hum,1)
    ])
    csv_file.flush()

    return line_time,

# ---------------- MAIN ----------------
if __name__=="__main__":
    threading.Thread(
        target=lambda: app.run(host="0.0.0.0",port=5000,debug=False,use_reloader=False),
        daemon=True).start()

    hostname=socket.gethostname()
    try: local_ip=socket.gethostbyname(hostname)
    except: local_ip="127.0.0.1"
    print(f"Dashboard at http://{local_ip}:5000")

    ser=serial.Serial(PORT,BAUD,timeout=2)
    time.sleep(1)

    ani=FuncAnimation(plt.gcf(),animate,interval=120)
    plt.tight_layout()
    try: plt.show()
    finally:
        csv_file.close()
        ser.close()
        print("CSV saved.")

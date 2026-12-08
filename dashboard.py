import base64
import html
import json
import threading
import time
from pathlib import Path

import altair as alt
import cv2
import numpy as np
import pandas as pd
import serial
import streamlit as st
from ultralytics import YOLO

from gcc_phat_circular_test import estimate_direction
from vehicle_sound_matching import match_sound_to_vehicle

try:
    from streamlit_js_eval import get_geolocation
except ImportError:
    get_geolocation = None

VEHICLE_CLASSES = [1, 2, 3, 5, 7]  # bicycle, motorcycle... car, bus, truck
HERE = Path(__file__).parent
EVENTS_FILE = HERE / "events.json"
SETTINGS_FILE = HERE / "settings.json"
DEFAULTS = {"port": "COM7", "camera": 0, "threshold": 90, "offset": 120,
            "location": "My location", "lat": 19.0860, "lon": 72.9081,
            "live": True}
STYLE = {"Honking": ("📢", "#e5383b"), "Noisy Exhaust": ("🏍️", "#f59e0b"),
         "Other noise": ("🔊", "#2563eb")}

st.set_page_config(page_title="Noise Violation Detection",
                   page_icon="🔊", layout="wide")

st.markdown("""<style>
.stApp, [data-testid="stHeader"] {background:#eaf4fd; color:#10324f;}
[data-testid="stSidebar"] {background:#cfe6fa;}
.stApp h1,.stApp h2,.stApp h3,.stApp p,.stApp label {color:#10324f;}
.block-container {padding-top:2.5rem;}
.card {background:#fff; border:1px solid #bcdcf5; border-radius:12px;
       padding:12px 14px; margin-bottom:8px; color:#10324f;}
.big {font-size:30px; font-weight:700; line-height:1.2;}
.small {font-size:12px; color:#52718c;}
.alert {display:flex; gap:10px;}
.alert img {width:80px; height:60px; object-fit:cover; border-radius:8px;}
.badge {color:#fff; border-radius:6px; padding:1px 7px; font-size:12px;}
</style>""", unsafe_allow_html=True)


# ---------------- storage ----------------
def load_json(path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


settings = {**DEFAULTS, **load_json(SETTINGS_FILE, {})}
events = load_json(EVENTS_FILE, [])


# ---------------- audio and video ----------------
@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")


def read_audio(esp):
    """Read one four-mic block that was requested with 'r'."""
    deadline = time.time() + 5
    while time.time() < deadline:
        line = esp.readline().strip()
        if line == b"ERROR":
            raise RuntimeError("ESP32 could not record. Check the jumpers.")
        if line.startswith(b"DATA "):
            frames = int(line.split()[1])
            raw = esp.read(frames * 8)
            if len(raw) != frames * 8:
                raise RuntimeError("Audio transfer was cut off.")
            data = np.frombuffer(raw, dtype="<i2").reshape(frames, 4)
            signals = data.T.astype(float) / 32768
            return signals - signals.mean(axis=1, keepdims=True)
    raise RuntimeError("No reply from ESP32. Press RESET and start again.")


def classify(signal, rate=48000):
    """Simple frequency rule, not a trained model."""
    power = np.abs(np.fft.rfft(signal * np.hanning(len(signal)))) ** 2
    freq = np.fft.rfftfreq(len(signal), 1 / rate)
    power = power[(freq >= 60) & (freq <= 6000)]
    freq = freq[(freq >= 60) & (freq <= 6000)]
    total = power.sum() + 1e-20
    if power[freq < 300].sum() / total > 0.5:
        return "Noisy Exhaust"
    if np.sort(power)[-40:].sum() / total > 0.5:  # a few strong tones
        return "Honking"
    return "Other noise"


def listen(esp, latest, stop):
    """Record audio in the background so the video does not wait for it."""
    try:
        number = 0
        while not stop.is_set():
            esp.reset_input_buffer()
            esp.write(b"r")
            signals = read_audio(esp)
            levels = 20 * np.log10(signals.std(axis=1) + 1e-12)
            # a mic that sends only zeros reads about -240, so leave it out
            dead = [name for name, v in zip(("Front", "Right", "Rear", "Left"),
                                             levels) if v < -100]
            if len(dead) == 4:
                raise RuntimeError("No signal from any mic. Check 3V3, GND, "
                                   "SCK, WS and the two clock jumpers.")
            quietest = int(np.argmin(np.where(levels < -100, np.inf, levels)))
            number += 1
            latest["audio"] = (number, float(levels[quietest]),
                               estimate_direction(signals),
                               classify(signals[quietest]), dead)
    except Exception as e:
        latest["error"] = e


def detect(model, frame):
    result = model.track(frame, persist=True, classes=VEHICLE_CLASSES,
                         conf=0.25, imgsz=640, verbose=False)[0]
    vehicles = []
    for box in result.boxes:
        x1, y1, x2, y2 = (int(v) for v in box.xyxy[0])
        track_id = int(box.id[0]) if box.id is not None else -1
        name = model.names[int(box.cls[0])]
        vehicles.append({"track_id": track_id, "class_name": name,
                         "center": ((x1 + x2) // 2, (y1 + y2) // 2),
                         "box": (x1, y1, x2, y2)})
    return vehicles


def thumbnail(image):
    ok, jpg = cv2.imencode(".jpg", cv2.resize(image, (160, 120)))
    return base64.b64encode(jpg.tobytes()).decode() if ok else ""


# ---------------- page pieces ----------------
def last_hour():
    return [e for e in events if time.time() - e["epoch"] <= 3600]


def card(box, icon, title, value, note):
    box.markdown(f'<div class="card">{icon} <b>{title}</b><div class="big">'
                 f'{value}</div><div class="small">{note}</div></div>',
                 unsafe_allow_html=True)


def show_cards(boxes):
    recent = last_hour()
    kinds = [e["type"] for e in recent]
    card(boxes[0], "📢", "Honking Noise", kinds.count("Honking"),
         "events (last hour)")
    card(boxes[1], "🏍️", "Noisy Exhaust", kinds.count("Noisy Exhaust"),
         "events (last hour)")
    card(boxes[2], "📍", "Hotspot Locations",
         len({e["location"] for e in recent}), "(last hour)")
    card(boxes[3], "🛡️", "Total Violations", len(recent), "(last hour)")


def alert_html(e):
    icon, colour = STYLE[e["type"]]
    picture = (f'<img src="data:image/jpeg;base64,{e["image"]}">'
               if e["image"] else "")
    return (f'<div class="card alert">{picture}<div>{icon} <b>{e["type"]}</b> '
            f'<span class="badge" style="background:{colour}">{e["db"]:.0f} dB'
            f'</span><div class="small">{e["time"]} · {e["vehicle"]}<br>'
            f'{html.escape(e["location"])}</div></div></div>')


def show_alerts(box, limit):
    newest = events[::-1][:limit]
    box.markdown("".join(map(alert_html, newest)) or
                 '<div class="card small">No alerts yet.</div>',
                 unsafe_allow_html=True)


def show_map(height):
    """Blue dot: where you are now. Red dots: alerts recorded nearby."""
    here = (settings["lat"], settings["lon"])
    places = {}
    for e in events:
        # far-away alerts are left out so the map stays centred on you
        if abs(e["lat"] - here[0]) < 0.02 and abs(e["lon"] - here[1]) < 0.02:
            key = (e["lat"], e["lon"])
            places[key] = places.get(key, 0) + 1
    rows = [{"lat": lat, "lon": lon, "size": 40 + 8 * min(n, 20),
             "color": "#e5383b"} for (lat, lon), n in places.items()]
    rows.append({"lat": here[0], "lon": here[1], "size": 30, "color": "#2563eb"})
    st.map(pd.DataFrame(rows), latitude="lat", longitude="lon", size="size",
           color="color", zoom=14, height=height)
    st.caption(f"You are shown at {here[0]:.5f}, {here[1]:.5f}")


def style_chart(chart):
    return (chart.properties(height=230, background="#ffffff")
            .configure_axis(labelColor="#10324f", titleColor="#10324f")
            .configure_legend(labelColor="#10324f", titleColor="#10324f",
                              orient="bottom"))


def colour_scale():
    return alt.Scale(domain=list(STYLE), range=[c for _, c in STYLE.values()])


def show_trend(box, history):
    if not history:
        box.info("The graph fills while monitoring runs.")
        return
    area = alt.Chart(pd.DataFrame(history)).mark_area(
        color="#7cc0f2", opacity=0.6, line={"color": "#1d78c1"}).encode(
        x=alt.X("when:T", title=None),
        y=alt.Y("db:Q", title="Noise level (dB)",
                scale=alt.Scale(domain=[30, 130], clamp=True)))
    box.altair_chart(style_chart(area), use_container_width=True, theme=None)


def show_donut(box):
    recent = last_hour()
    if not recent:
        box.info("No events in the last hour.")
        return
    counts = pd.DataFrame(recent).groupby("type").size().reset_index(name="events")
    donut = alt.Chart(counts).mark_arc(innerRadius=55).encode(
        theta="events:Q",
        color=alt.Color("type:N", scale=colour_scale(), title=None),
        tooltip=["type", "events"])
    box.altair_chart(style_chart(donut), use_container_width=True, theme=None)


# ---------------- live monitoring ----------------
def monitor(cards, alerts, trend, donut, video, status):
    history = st.session_state.setdefault("history", [])
    camera = None
    try:
        status.info("Starting...")
        model = load_model()
        camera = cv2.VideoCapture(int(settings["camera"]))
        if not camera.isOpened():
            raise RuntimeError("Camera not detected.")
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        with serial.Serial(settings["port"], 921600, timeout=3) as esp:
            time.sleep(2)
            latest, stop = {}, threading.Event()
            listener = threading.Thread(target=listen,
                                        args=(esp, latest, stop), daemon=True)
            listener.start()
            seen, last_event, drawn = 0, 0.0, 0.0
            try:
                while True:
                    if "error" in latest:
                        raise latest["error"]
                    ok, frame = camera.read()
                    if not ok:
                        raise RuntimeError("Could not read from the camera.")
                    clean = frame.copy()
                    vehicles = detect(model, frame)
                    for v in vehicles:
                        x1, y1, x2, y2 = v["box"]
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (235, 140, 20), 2)
                        cv2.putText(frame, v["class_name"], (x1, max(y1 - 8, 20)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (235, 140, 20), 2)

                    if "audio" in latest and latest["audio"][0] != seen:
                        seen, dbfs, angle, kind, dead = latest["audio"]
                        db = dbfs + settings["offset"]
                        history.append({"when": pd.Timestamp.now().isoformat(),
                                        "db": round(db, 1)})
                        del history[:-300]
                        loud = db > settings["threshold"]
                        status.markdown(
                            f"**Sound level:** {db:.1f} dB" +
                            (f" · **Direction:** {angle:.0f}° · {kind}" if loud else "") +
                            (f"  \n⚠️ **No signal from: {', '.join(dead)}**" if dead else ""))

                        if loud and time.time() - last_event > 8:
                            last_event = time.time()
                            match = match_sound_to_vehicle(vehicles, angle,
                                                           frame.shape[1])
                            vehicle, picture = "vehicle not identified", clean
                            if match:
                                vehicle = (f"ID {match['vehicle_id']} "
                                           f"{match['vehicle_type']}")
                                for v in vehicles:
                                    if v["track_id"] == match["vehicle_id"]:
                                        x1, y1, x2, y2 = v["box"]
                                        picture = clean[max(y1, 0):y2, max(x1, 0):x2]
                            events.append({
                                "epoch": time.time(),
                                "time": time.strftime("%d-%m %H:%M:%S"),
                                "type": kind, "db": round(db, 1),
                                "direction": angle, "vehicle": vehicle,
                                "location": settings["location"],
                                "lat": settings["lat"], "lon": settings["lon"],
                                "image": thumbnail(picture)})
                            del events[:-500]
                            EVENTS_FILE.write_text(json.dumps(events),
                                                   encoding="utf-8")
                            show_cards(cards)
                            show_alerts(alerts, 5)
                            show_donut(donut)

                    if time.time() - drawn > 3:
                        drawn = time.time()
                        show_trend(trend, history)
                    video.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                                use_container_width=True)
            finally:
                stop.set()
                listener.join(timeout=10)
    except Exception as e:
        status.error(f"Error: {e}")
    finally:
        if camera is not None:
            camera.release()


# ---------------- live location ----------------
def update_location():
    """Ask the browser where this laptop is. Returns a status message."""
    if not settings["live"]:
        return "Using the location typed in Settings"
    if get_geolocation is None:
        return "Saved location (streamlit-js-eval is not installed)"
    if "gps" not in st.session_state:
        reply = get_geolocation()
        if reply and "coords" in reply:
            st.session_state["gps"] = reply["coords"]
        elif reply and "error" in reply:
            return "Saved location (browser did not share location)"
        else:
            return "Saved location (waiting for the browser...)"
    gps = st.session_state["gps"]
    settings["lat"], settings["lon"] = gps["latitude"], gps["longitude"]
    return f"Live location (within about {gps['accuracy']:.0f} m)"


# ---------------- navigation ----------------
with st.sidebar:
    st.header("🔊 Noise Watch")
    page = st.radio("Menu", ["🏠 Dashboard", "📍 Live Map", "🔔 Alerts",
                             "📄 Reports", "⚙️ Settings"],
                    label_visibility="collapsed")
    run = st.toggle("Run live monitoring") if "Dashboard" in page else False
    st.caption("📍 " + update_location())
    st.caption("Quieter roads. Healthier cities.")

if "Dashboard" in page:
    main, side = st.columns([3.4, 1])
    with side:
        st.subheader("🔔 Recent Alerts")
        alerts = st.empty()
    with main:
        cards = [c.empty() for c in st.columns(4)]
        st.subheader("📍 Noise Pollution Hotspots")
        show_map(300)
        a, b, c = st.columns([1.2, 1, 1.2])
        with a:
            st.markdown("**📈 Noise Level Trend**")
            trend = st.empty()
        with b:
            st.markdown("**🍩 Noise Source Distribution**")
            donut = st.empty()
        with c:
            st.markdown("**📷 Live Camera Feed**")
            video = st.empty()
            status = st.empty()
    show_cards(cards)
    show_alerts(alerts, 5)
    show_trend(trend, st.session_state.get("history", []))
    show_donut(donut)
    if run:
        monitor(cards, alerts, trend, donut, video, status)
    else:
        video.info("Turn on 'Run live monitoring' in the menu.")

elif "Map" in page:
    st.subheader("📍 Live Map")
    show_map(600)

elif "Alerts" in page:
    st.subheader("🔔 All Alerts")
    show_alerts(st.empty(), 100)

elif "Reports" in page:
    st.subheader("📄 Reports")
    if events:
        table = pd.DataFrame(events).drop(columns=["image", "epoch"])
        st.dataframe(table, use_container_width=True)
        st.download_button("Download CSV", table.to_csv(index=False),
                           "violations.csv", "text/csv")
        if st.button("Delete all events"):
            EVENTS_FILE.unlink(missing_ok=True)
            st.rerun()
    else:
        st.info("No events recorded yet.")

else:
    st.subheader("⚙️ Settings")
    with st.form("settings"):
        new = {
            "port": st.text_input("ESP32 serial port", settings["port"]),
            "camera": st.number_input("Camera index", 0, 10, settings["camera"]),
            "threshold": st.slider("Violation threshold (dB)", 40, 120,
                                   settings["threshold"]),
            "offset": st.slider("Calibration offset (dB)", 90, 150,
                                settings["offset"]),
            "location": st.text_input("Location name", settings["location"]),
            "live": st.checkbox("Use browser location (untick to type it below)",
                                settings["live"]),
            "lat": st.number_input("Latitude", value=settings["lat"], format="%.5f"),
            "lon": st.number_input("Longitude", value=settings["lon"], format="%.5f"),
        }
        if st.form_submit_button("Save"):
            SETTINGS_FILE.write_text(json.dumps(new), encoding="utf-8")
            st.rerun()
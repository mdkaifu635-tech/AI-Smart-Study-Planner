import os
from datetime import date, datetime, timedelta

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from sqlalchemy import create_engine, Column, Integer, String, Float, Date, Boolean
from sqlalchemy.orm import declarative_base, sessionmaker
from sklearn.feature_extraction import DictVectorizer
from sklearn.tree import DecisionTreeClassifier

load_dotenv()
st.set_page_config(page_title="AI Smart Study Planner", page_icon="📚", layout="wide")

# ---------------- Database ----------------
engine = create_engine("sqlite:///study_planner.db", connect_args={"check_same_thread": False})
Base = declarative_base()
Session = sessionmaker(bind=engine)

class StudyTask(Base):
    __tablename__ = "study_tasks"
    id = Column(Integer, primary_key=True)
    subject = Column(String(100), nullable=False)
    topic = Column(String(200), nullable=False)
    difficulty = Column(String(20), nullable=False)
    estimated_hours = Column(Float, nullable=False)
    deadline = Column(Date, nullable=False)
    completed = Column(Boolean, default=False)
    priority = Column(String(20), default="Medium")

Base.metadata.create_all(engine)

def get_tasks():
    with Session() as db:
        rows = db.query(StudyTask).order_by(StudyTask.deadline).all()
        return [{
            "id": x.id, "subject": x.subject, "topic": x.topic,
            "difficulty": x.difficulty, "estimated_hours": x.estimated_hours,
            "deadline": x.deadline, "completed": x.completed, "priority": x.priority
        } for x in rows]

def add_task(subject, topic, difficulty, hours, deadline):
    priority = predict_priority(difficulty, hours, deadline)
    with Session() as db:
        db.add(StudyTask(subject=subject, topic=topic, difficulty=difficulty,
                         estimated_hours=hours, deadline=deadline, priority=priority))
        db.commit()

def update_task(task_id, completed):
    with Session() as db:
        task = db.query(StudyTask).filter_by(id=task_id).first()
        if task:
            task.completed = completed
            db.commit()

def delete_task(task_id):
    with Session() as db:
        task = db.query(StudyTask).filter_by(id=task_id).first()
        if task:
            db.delete(task)
            db.commit()

# ---------------- ML priority model ----------------
# A small, transparent training set demonstrates supervised classification.
TRAINING = [
    ("Easy", 1, 14, "Low"), ("Medium", 2, 10, "Medium"),
    ("Hard", 3, 3, "High"), ("Hard", 5, 2, "High"),
    ("Medium", 1, 2, "High"), ("Easy", 2, 2, "Medium"),
    ("Easy", 1, 7, "Low"), ("Medium", 4, 4, "High"),
    ("Hard", 2, 10, "Medium"), ("Medium", 3, 14, "Medium"),
    ("Easy", 3, 3, "High"), ("Hard", 1, 20, "Medium")
]
vec = DictVectorizer(sparse=False)
X_train = vec.fit_transform([
    {"difficulty": d, "hours": h, "days_left": days}
    for d, h, days, label in TRAINING
])
y_train = [label for d, h, days, label in TRAINING]
model = DecisionTreeClassifier(max_depth=4, random_state=42)
model.fit(X_train, y_train)

def predict_priority(difficulty, hours, deadline):
    days_left = max(0, (deadline - date.today()).days)
    features = vec.transform([{"difficulty": difficulty, "hours": hours, "days_left": days_left}])
    return str(model.predict(features)[0])


# ---------------- Gemini assistant ----------------
import os
import time
import random
from google import genai

def ask_gemini(prompt):
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        return "Add GEMINI_API_KEY to your .env file to enable the AI assistant."

    try:
        client = genai.Client(api_key=api_key)

        for attempt in range(4):
            try:
                response = client.models.generate_content(
                    model="gemini-3.8-flash",
                    contents=prompt
                )

                return response.text or "I couldn't generate a response. Please try again."

            except Exception as exc:
                error = str(exc)

                if "503" in error or "UNAVAILABLE" in error:
                    if attempt < 3:
                        delay = (2 ** attempt) + random.uniform(0, 1)
                        time.sleep(delay)
                    else:
                        return (
                            "Gemini is currently experiencing high demand. "
                            "Please try again in a few minutes."
                        )
                else:
                    return f"Gemini request failed: {error}"

    except Exception as exc:
        return f"Gemini connection failed: {exc}"

# ---------------- UI ----------------
st.title("📚 AI-Based Smart Study Planner")
st.caption("Plan smarter, stay organised, and track your learning progress.")

tasks = get_tasks()
completed = sum(1 for t in tasks if t["completed"])
total = len(tasks)
hours_left = sum(t["estimated_hours"] for t in tasks if not t["completed"])
progress = completed / total if total else 0

m1, m2, m3, m4 = st.columns(4)
m1.metric("Total tasks", total)
m2.metric("Completed", completed)
m3.metric("Pending hours", f"{hours_left:.1f} h")
m4.metric("Completion", f"{progress:.0%}")

st.progress(progress)

tab_dashboard, tab_add, tab_schedule, tab_ai, tab_analytics = st.tabs(
    ["🏠 Dashboard", "➕ Add task", "🗓️ Study schedule", "🤖 AI assistant", "📊 Analytics"]
)

with tab_dashboard:
    st.subheader("Your study tasks")
    if not tasks:
        st.info("No tasks yet. Open 'Add task' to create your first study task.")
    else:
        for task in tasks:
            c1, c2, c3, c4 = st.columns([4, 1.3, 1.3, 1])
            status = "✅" if task["completed"] else "⏳"
            c1.markdown(f"**{status} {task['subject']} — {task['topic']}**")
            c1.caption(f"Due: {task['deadline']} · {task['estimated_hours']} hour(s)")
            c2.write(task["priority"])
            c3.write(task["difficulty"])
            if c4.button("Delete", key=f"del_{task['id']}"):
                delete_task(task["id"])
                st.rerun()
            checked = st.checkbox("Mark completed", value=task["completed"], key=f"done_{task['id']}")
            if checked != task["completed"]:
                update_task(task["id"], checked)
                st.rerun()

with tab_add:
    st.subheader("Add a study task")
    with st.form("add_task_form", clear_on_submit=True):
        subject = st.text_input("Subject", placeholder="e.g. Machine Learning")
        topic = st.text_input("Topic", placeholder="e.g. Decision Trees")
        difficulty = st.select_slider("Difficulty", options=["Easy", "Medium", "Hard"], value="Medium")
        hours = st.number_input("Estimated study time (hours)", min_value=0.5, max_value=24.0, value=2.0, step=0.5)
        deadline = st.date_input("Deadline", min_value=date.today(), value=date.today() + timedelta(days=7))
        submitted = st.form_submit_button("Save task", type="primary")
        if submitted:
            if not subject.strip() or not topic.strip():
                st.error("Please enter both a subject and a topic.")
            else:
                add_task(subject.strip(), topic.strip(), difficulty, float(hours), deadline)
                st.success("Task saved. ML priority has been assigned.")
                st.rerun()

with tab_schedule:
    st.subheader("Suggested study schedule")
    available = st.number_input("Available study hours per day", min_value=0.5, max_value=16.0, value=3.0, step=0.5)
    pending = [t for t in tasks if not t["completed"]]
    if not pending:
        st.info("Add pending tasks to generate a schedule.")
    else:
        # Highest priority first, then nearest deadline.
        rank = {"High": 0, "Medium": 1, "Low": 2}
        pending.sort(key=lambda t: (rank.get(t["priority"], 1), t["deadline"]))
        day = date.today()
        remaining = float(available)
        schedule = []
        for task in pending:
            duration = float(task["estimated_hours"])
            while duration > 0:
                if remaining <= 0:
                    day += timedelta(days=1)
                    remaining = float(available)
                chunk = min(duration, remaining)
                schedule.append({"Date": day, "Subject": task["subject"], "Topic": task["topic"], "Hours": chunk})
                duration -= chunk
                remaining -= chunk
        st.dataframe(pd.DataFrame(schedule), use_container_width=True, hide_index=True)
        st.caption("This is an automatically generated estimate. Adjust it around classes, breaks, and other commitments.")

with tab_ai:
    st.subheader("Ask your AI study assistant")
    st.write("Ask for explanations, revision strategies, or a study plan based on your tasks.")
    question = st.text_area("Your question", placeholder="Create a 5-day revision plan for my pending topics...")
    if st.button("Ask Gemini", type="primary"):
        if question.strip():
            task_context = "\n".join(
                f"- {t['subject']}: {t['topic']} | {t['difficulty']} | {t['estimated_hours']}h | due {t['deadline']} | {t['priority']} priority"
                for t in tasks if not t["completed"]
            ) or "No pending tasks."
            with st.spinner("Thinking..."):
                answer = ask_gemini(
                    "You are a friendly study planning assistant. Give practical, age-appropriate, "
                    "clear advice. Do not claim to know the student's timetable beyond this data.\n"
                    f"Pending tasks:\n{task_context}\n\nStudent question: {question}"
                )
            st.markdown(answer)
        else:
            st.warning("Enter a question first.")

with tab_analytics:
    st.subheader("Study progress analytics")
    if not tasks:
        st.info("Analytics will appear after you add tasks.")
    else:
        df = pd.DataFrame(tasks)
        left, right = st.columns(2)
        with left:
            counts = df["priority"].value_counts().reindex(["High", "Medium", "Low"], fill_value=0)
            fig, ax = plt.subplots()
            counts.plot(kind="bar", ax=ax)
            ax.set_title("Tasks by priority")
            ax.set_xlabel("Priority")
            ax.set_ylabel("Number of tasks")
            st.pyplot(fig)
            plt.close(fig)
        with right:
            status_counts = pd.Series({
                "Completed": int(df["completed"].sum()),
                "Pending": int((~df["completed"]).sum())
            })
            fig, ax = plt.subplots()
            status_counts.plot(kind="pie", autopct="%1.0f%%", ax=ax, ylabel="")
            ax.set_title("Task completion")
            st.pyplot(fig)
            plt.close(fig)
        st.dataframe(df[["subject", "topic", "difficulty", "estimated_hours", "deadline", "priority", "completed"]],
                     use_container_width=True, hide_index=True)

st.divider()
st.caption(" AI responses Generated and u can ask any  questions.")

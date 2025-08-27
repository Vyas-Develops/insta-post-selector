# app/crew_setup.py
from crewai import Agent, Crew, Task
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os

load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise RuntimeError("OPENAI_API_KEY missing in .env")

llm = ChatOpenAI(model="gpt-4o-mini", api_key=api_key)

# --- Agents ---
selector = Agent(
    role="Photo Selector",
    goal="Pick the most Instagram-worthy photos and justify why.",
    backstory="Expert in aesthetics and engagement.",
    llm=llm,
)

editor = Agent(
    role="Photo Editor",
    goal="Enhance photos to match the inferred mood/vibe.",
    backstory="Photo editing pro with mood-based presets.",
    llm=llm,
)

captioner = Agent(
    role="Caption Writer",
    goal="Write catchy, natural captions and relevant hashtags.",
    backstory="IG strategist who avoids clichés and try-hard tone.",
    llm=llm,
)

music = Agent(
    role="Music Recommender",
    goal="Suggest trending songs that match the vibe for IG Reels.",
    backstory="Trendy DJ who tracks what works on Instagram.",
    llm=llm,
)

aggregator = Agent(
    role="Result Aggregator",
    goal="Assemble a single JSON result with all outputs.",
    backstory="Careful finisher who formats clean, valid JSON.",
    llm=llm,
)

# --- Tasks ---
select_task = Task(
    description="""
    Select the most Instagram-worthy photo(s) from the provided list.
    
    Photos available (absolute or relative paths): {photos}
    
    Evaluation criteria:
    - Evaluate sharpness, composition, lighting, subject clarity, uniqueness
    - Prefer faces with open eyes, interesting backgrounds, minimal motion blur
    
    Return JSON only: {"best":"...","shortlist":["..."],"reason":"..."}
    """,
    expected_output='{"best": "...", "shortlist": ["..."], "reason": "..."}',
    agent=selector,
)

edit_task = Task(
    description="""
    Edit the selected best photo to match its inferred mood/vibe.
    
    Instructions:
    - Input is the selector JSON. Read the 'best' path and edit that file
    - Apply gentle enhancements: exposure, contrast, color balance
    - If cozy: warm tones; adventurous: punchy contrast/clarity; calm: softer highlights
    - Assume the app performs pixel edits; you describe edits and final path you will save to
    
    Return JSON only: {"edited_path":"...","edits_applied":"..."}
    """,
    expected_output='{"edited_path": "...", "edits_applied": "..."}',
    agent=editor,
    context=[select_task],
)

caption_task = Task(
    description="""
    Write captions and hashtags for the edited photo.
    
    Instructions:
    - You will receive editor JSON (edited_path) and selector reason
    - Write: 1 main caption (<= 20 words), 2 alternates (<= 12 words each), 5–10 hashtags
    - Avoid clichés and try-hard tone. No hyphens. Keep it natural
    
    Return JSON only: {"main":"...","alt1":"...","alt2":"...","hashtags":["..."],"mood":"..."}
    """,
    expected_output='{"main": "...", "alt1": "...", "alt2": "...", "hashtags": ["..."], "mood": "..."}',
    agent=captioner,
    context=[select_task, edit_task],
)

music_task = Task(
    description="""
    Suggest music that fits the vibe of the edited photo and captions.
    
    Instructions:
    - Use the caption mood and selector reason to infer vibe
    - Suggest 1–2 recognizable songs suitable for IG Reels. Include artist names
    
    Return JSON only: {"tracks":[{"name":"...","artist":"..."}]}
    """,
    expected_output='{"tracks": [{"name": "...", "artist": "..."}]}',
    agent=music,
    context=[caption_task],
)

aggregate_task = Task(
    description="""
    Aggregate all prior outputs into one final JSON bundle.
    
    Combine selector, editor, caption, and music JSONs into a final JSON with structure:
    {
      "best_photo": {"path": "...", "reason": "...", "shortlist": ["..."]},
      "edited_photo": {"path": "...", "edits": "..."},
      "captions": {"main": "...", "alt1": "...", "alt2": "...", "hashtags": ["..."], "mood": "..."},
      "music": {"tracks": [{"name": "...", "artist": "..."}]}
    }
    
    Return ONLY this JSON.
    """,
    expected_output='{"best_photo": {...}, "edited_photo": {...}, "captions": {...}, "music": {...}}',
    agent=aggregator,
    context=[select_task, edit_task, caption_task, music_task],
)

tasks = [select_task, edit_task, caption_task, music_task, aggregate_task]

# --- Crew (sequential execution, no manager/DelegateWork tool involved) ---
crew = Crew(
    agents=[selector, editor, captioner, music, aggregator],
    tasks=tasks,
    process="sequential",
    verbose=True,
)

def run_agents(photo_paths: list[str]):
    # Make the photo list available in task contexts via {photos}
    return crew.kickoff(inputs={"photos": photo_paths})
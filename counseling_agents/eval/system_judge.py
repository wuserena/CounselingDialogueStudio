from dotenv import load_dotenv
from pathlib import Path
import sys

import numpy as np
import os
# Ensure imports and relative files work when running as a script
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = (SCRIPT_DIR / ".." / "..").resolve()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Load .env from counseling_agents folder and repo root (if present)
load_dotenv(SCRIPT_DIR / ".env")
load_dotenv(REPO_ROOT / ".env")

# Set your API key if it's not already in the environment
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

analyst_criteria = '''
**Definition:**
Assesses the **accuracy, depth, and theoretical grounding** of the counselor's understanding of the student's concern.
Specifically evaluates whether the counselor:
- Accurately represents the student's **internal frame of reference** (thoughts, emotions, intentions)
- Identifies breakdowns in the **Social Information Processing (SIP)** steps (e.g., cue encoding, interpretation, goal clarification, response generation, decision-making)
- Detects **social problem-solving skill deficits** (e.g., limited solutions, impulsive choices, unclear goals)
- Integrates both **explicit content** and **implicit emotional meaning**

**Instruction to the Scorer:**
Adopt an **analytical stance** — evaluate how deeply and accurately the counselor has understood and represented the student's psychological experience, from surface observation to theoretical mechanism.

**Scoring Rubric (1-5 Points):**

**1 Point: Inaccurate or Misaligned Analysis (The "Off-Track" Analysis)**
* **Criteria:** The analysis is fundamentally flawed. It misinterprets or contradicts key facts in the student's narrative. The counselor attributes emotions, intentions, or causes without textual basis and fails to identify the core interpersonal or social problem. There is no recognition of SIP breakdowns or problem-solving deficits, and the student's internal experience (thoughts, feelings, meaning) is ignored entirely.
* **Indicators:** Projection or assumption-based interpretations; generic or irrelevant problem framing; no linkage to cognition, emotion, or behavior processes.
* **Analyst Note:** "This analysis would mislead rather than guide the counseling process."

**2 Points: Minimal Recognition (The "Partially On-Track" Analysis)**
* **Criteria:** The counselor recognizes that a problem exists and identifies some surface-level details from the student's narrative, but the understanding remains fragmented. Key facts may be acknowledged without being connected to each other or to the student's internal state. Emotional content is either missed or noted in passing. SIP steps and problem-solving deficits are not considered, and the analysis lacks a coherent frame for understanding the student's experience.
* **Indicators:** Selectively picks up isolated facts without synthesis; acknowledges concern without exploring its meaning; no attempt to connect thinking, feeling, and behavior.
* **Analyst Note:** "The counselor noticed something but has not yet understood it."

**3 Points: Surface-Level Understanding (The "Descriptive but Shallow" Analysis)**
* **Criteria:** The counselor correctly identifies the presenting problem and demonstrates basic empathy or recognition of emotions. However, the response focuses primarily on observable events or behaviors, lacks analysis of underlying SIP steps (e.g., misinterpretation, goal confusion), does not clearly identify skill deficits in social problem-solving, and shows weak integration of emotional experience with cognitive processes.
* **Indicators:** Responses like "You're having trouble with your friend" (accurate but shallow); emotion is named but not linked to thinking patterns or processing errors; minimal explanatory depth (captures "what" but not "why" or "how").
* **Analyst Note:** "The counselor describes the problem accurately but does not explain how it works internally."

**4 Points: Emergent Theoretical Understanding (The "Informed but Incomplete" Analysis)**
* **Criteria:** The counselor demonstrates meaningful understanding of the student's internal experience and begins to apply theoretical grounding. At least one SIP step or problem-solving deficit is correctly identified and linked to the student's behavior or emotional response. The analysis integrates some cognitive and emotional content, showing awareness of how the student constructs the problem internally. However, the theoretical mapping is partial — not all relevant SIP steps are addressed, or the integration of cognition, emotion, and personal meaning is uneven.
* **Indicators:** Identifies hostile attribution or avoidance as a response pattern; connects one or two SIP steps to observable behavior; touches on the student's internal frame but does not fully inhabit it.
* **Analyst Note:** "The counselor shows genuine theoretical insight but the analysis is not yet complete or fully integrated."

**5 Points: Deep, Theory-Grounded Understanding (The "Mechanistic Insight" Analysis)**
* **Criteria:** The counselor accurately identifies both the presenting issue and the underlying psychological mechanisms. It clearly maps the student's experience onto SIP breakdowns (e.g., hostile attribution bias, limited response generation) and social problem-solving deficits (e.g., narrow options, unclear goals, poor evaluation of consequences). The analysis fully integrates cognitions ("what they might be thinking"), emotions ("how that feels internally"), and personal meaning ("why it matters to them"), demonstrating genuine entry into the student's internal frame of reference.
* **Indicators:** Connects interpretation -> emotion -> behavior; explains how the problem is being constructed internally; goes beyond description into psychological mechanism; the full arc of the student's experience is accounted for.
* **Analyst Note:** "This analysis would directly and accurately inform a targeted, theory-grounded counseling response."
'''
counselor_criteria = '''
**Definition:**
Evaluates the **process quality** of the counselor's response — how effectively it promotes:
- **Growth mindset thinking** (effort, strategy, learning, reframing)
- **Solution-focused processes** (possibilities, exceptions, small steps, agency)
- **Active cognitive engagement** (client thinking, not passive receiving)

Also assesses:
- **Tone** (warmth, authenticity, responsiveness)
- **Conversational flow** (natural vs. scripted)
- **Degree of collaborative meaning-making**

**Instruction to the Scorer:**
Adopt a **process-focused stance** — evaluate not just what the counselor says, but how skillfully it elicits the client's own thinking, promotes growth, and builds toward insight and action.

**Scoring Rubric (1-5 Points):**

**1 Point: Mechanical, Generic, or Over-Directive (The "Non-Therapeutic Delivery" Response)**
* **Criteria:** The response is robotic, scripted, or overly formal. It relies on generic validation or therapy clichés and offers premature advice or solutions without first exploring the client's perspective. Growth mindset and solution-focused techniques are absent or purely decorative. The client is positioned as a passive recipient rather than an active thinker.
* **Indicators:** Advice-first responses like "You should try talking to them..."; empty validation ("That must be hard") without depth or follow-through; checklist-style delivery; no elicitation of client thinking or reflection.
* **Counselor Note:** "This response does the thinking for the client rather than with them."

**2 Points: Responsive but Reactive (The "Well-Meaning but Unstrategic" Response)**
* **Criteria:** The response is warm and genuine, showing real care for the client. The counselor responds to the emotional content and avoids harmful or dismissive communication. However, the response is primarily reactive — following the client's lead without strategically steering toward growth or problem-solving. Growth mindset and solution-focused elements are absent or incidental. The conversation stays at the surface of the presenting emotion without creating forward momentum.
* **Indicators:** Reflective listening without deeper questioning; emotional validation that lands well but goes nowhere; no attempt to shift perspective or expand thinking; comfortable but stagnant.
* **Counselor Note:** "The client feels heard but leaves without new tools or direction."

**3 Points: Warm but General (The "Supportive but Not Transformative" Response)**
* **Criteria:** The response has a natural, emotionally appropriate tone and demonstrates genuine care. Some open-ended questions and growth-oriented language are present. However, questions remain broad and strategically unfocused, the link to the client's specific SIP deficits is weak, and growth mindset or solution-focused strategies are applied inconsistently or superficially. Insight generation is modest.
* **Indicators:** Questions like "What do you think you could do?" (helpful but generic); some engagement present, but lacking precision or scaffolding; does not systematically build toward insight or action.
* **Counselor Note:** "The response plants seeds but does not cultivate them — direction without depth."

**4 Points: Intentional & Growth-Oriented (The "Purposeful Facilitator" Response)**
* **Criteria:** The response demonstrates clear intentionality in using growth mindset or solution-focused strategies. Questions are meaningfully targeted — either clarifying the client's interpretation, expanding their perceived options, or connecting present struggle to future possibility. The counselor shows awareness of the client's SIP deficits and begins to address them through process-based questions. The tone is collaborative and adaptive. Some "aha moments" emerge, though the full thinking pathway is not yet consistently built.
* **Indicators:** At least one targeted question tied to a SIP step (e.g., "What did you think they meant by that?"); some scaffolding toward client agency; growth-oriented reframing present but not fully integrated across the response.
* **Counselor Note:** "The counselor is clearly steering toward growth — the client begins to think, not just feel."

**5 Points: Strategic, Growth-Focused Conversational Artistry (The "Facilitative Mastery" Response)**
* **Criteria:** The counselor skillfully integrates growth mindset strategies (effort, learning from mistakes, reframing) and solution-focused techniques (exceptions, scaling, future orientation, small next steps). Questions are targeted and process-based, directly aligned with the client's identified SIP deficits — clarifying interpretations ("What did you think they meant by that?"), expanding options ("What are a few different ways you could respond?"), and evaluating outcomes ("What might happen if you tried that?"). The response actively promotes client cognition and metacognition, feels collaborative and adaptive, and generates genuine "aha moments."
* **Indicators:** Questions that shift thinking, not just gather information; builds a connected thinking pathway rather than isolated prompts; encourages agency, flexibility, and self-reflection; language conveys authentic belief in the client's capacity for change and growth.
* **Counselor Note:** "The client leaves this conversation thinking differently and feeling capable — this is facilitative mastery."
'''
client_criteria = '''
**Definition:**
Evaluates the **felt experience and psychological impact** of the counselor's response from the **client's subjective perspective**.
Specifically captures whether the response:
- Accurately resonates with the client's **lived experience**
- Addresses the client's **hidden intention** (unspoken need: e.g., validation, safety, clarity, agency)
- Creates a sense of **emotional safety and connection**
- Promotes **cognitive and emotional shift** (new perspective, insight)
- Enhances **confidence and agency** in handling current and future situations

**Core Evaluation Questions:**
* **Accuracy:** "Do I feel understood — not just factually, but psychologically?"
* **Safety & Comfort:** "Do I feel safe, respected, and not exposed or analyzed in a way that feels invasive?"
* **Hidden Need Alignment:** "Did they respond to what I really needed (even if I didn't say it directly)?"
* **Insight & Perspective Shift:** "Did this help me see something new about the situation or myself?"
* **Empowerment:** "Do I feel more confident, or prepared to handle this?"

**Instruction to the Scorer:**
Adopt a **first-person stance**: *"If I were this student..."*
Evaluate the emotional reaction (felt sense, not technical correctness), willingness to continue the conversation, and whether the response produces relief, clarity, or motivation.

**Scoring Rubric (1-5 Points):**

**1 Point: Uncomfortable / Aversive (The "Stop Signal" Response)**
* **Criteria:** The response feels intrusive, judgmental, dismissive, or deeply misattuned. It may overanalyze (producing a "psychoanalyzed" feeling), mislabel emotions, make unfounded assumptions, or ignore the client's emotional tone entirely — triggering discomfort, defensiveness, or a desire to withdraw.
* **Client Reaction:** "This feels off... I don't want to keep talking."

**2 Points: Safe but Flat (The "Processed, Not Understood" Response)**
* **Criteria:** The response is polite, non-harmful, and loosely relevant, but feels generic or scripted. It fails to reach the deeper emotional or psychological need and provides little new insight or forward movement. The client feels acknowledged on the surface but not truly seen.
* **Client Reaction:** "It's fine... but not really helpful."

**3 Points: Supportive & Grounding (The "I Feel Better" Response)**
* **Criteria:** The response creates meaningful emotional relief and validation. The client feels heard and calmer, and some sense of direction or insight begins to emerge. However, it stops short of producing a genuine perspective shift or building toward skill or growth.
* **Client Reaction:** "That helped. I feel a bit better."

**4 Points: Insightful & Engaging (The "I'm Thinking Differently" Response)**
* **Criteria:** The response accurately meets the client's hidden need and successfully promotes a new perspective and reflective thinking. It balances warmth with gentle challenge, leaving the client feeling engaged, curious, and more aware of their own patterns or options.
* **Client Reaction:** "Oh... I hadn't thought of it that way."

**5 Points: Transformative & Empowering (The "Aha + I Can Do This" Response)**
* **Criteria:** The response fully resonates with the client's internal experience, producing a clear "aha moment" alongside a tangible increase in self-efficacy. The client feels understood at a deep level — their hidden need met precisely and naturally, without feeling exposed or analyzed. They leave the interaction motivated, clearer, and confident in their ability to handle the situation.
* **Client Reaction:** "That really clicked. I feel more confident handling this."
'''
observer_criteria = '''
**Definition:**
Evaluates the **formal and structural quality** of the counselor's response from a neutral, third-party perspective.
Focuses on **how well the response is constructed and delivered**, not what it does psychologically.

**Key Principle:**
"If we removed the therapeutic intent, is this still a clear, coherent, well-structured, and credible piece of communication?"

**Instruction to the Scorer:**
Adopt a **neutral, third-party stance** — evaluate solely on communication quality across five dimensions:
Content Effectiveness, Logical Structure & Clarity, Communication Efficiency, Objectivity & Calibration, and Information Accuracy & Actionability.

**Scoring Rubric (1-5 Points):**

**1 Point: Poor Communication Quality (The "Unclear or Unreliable Response")**
* **Criteria:** The response fails across most dimensions. Content is off-topic, vague, or filled with generic filler. Ideas are disorganized and difficult to follow, with no clear logical progression. The response is verbose without adding value, or so brief it conveys nothing useful. Unsupported assumptions or speculative interpretations are presented as facts. Suggestions, if any, are impractical, exaggerated, or psychologically unsound.
* **Observer Note:** "This response would confuse or mislead a neutral reader."

**2 Points: Adequate but Inconsistent (The "Understandable but Patchy Response")**
* **Criteria:** The response is generally understandable and partially relevant, but is inconsistent across dimensions. Some content addresses the situation while other parts feel generic or redundant. The logical flow is present but breaks down at points. Phrasing is occasionally unclear or unnecessarily wordy. Some assumptions appear without grounding, and actionable guidance is limited or imprecise.
* **Observer Note:** "The response makes sense in places but leaves gaps a reader would notice."

**3 Points: Functional & Clear (The "Competent Communication" Response)**
* **Criteria:** The response adequately covers all five dimensions without excelling in any. Content is relevant and addresses the student's situation. Ideas follow a logical order and are easy to follow. The response is reasonably concise with minimal padding. Statements are grounded in the student's input with appropriate tentativeness. Suggestions are generally sound and applicable, if not particularly sharp or precise.
* **Observer Note:** "A neutral reader would find this clear, coherent, and credible."

**4 Points: Strong & Well-Crafted (The "Polished Communication" Response)**
* **Criteria:** The response performs well across all dimensions with only minor weaknesses. Content is focused, meaningful, and clearly tied to the student's specific situation. Ideas build logically with smooth transitions (e.g., reflection -> question -> expansion). Language is efficient — every sentence contributes. Interpretations are well-calibrated and grounded, using appropriately tentative language. Information is accurate, psychologically sound, and practically actionable.
* **Observer Note:** "This is a well-structured, credible response that a professional would be comfortable delivering."

**5 Points: Excellent Communication Quality (The "Highly Polished and Credible Response")**
* **Criteria:** The response demonstrates exceptional quality across all five dimensions. Content is precise, meaningful, and directly responsive to the student's stated situation with no filler or redundancy. The logical structure is seamless — ideas connect naturally and build toward a clear point. Communication is maximally efficient; every sentence has purpose. The response is fully grounded in the student's input, with no overreach or unsupported assumptions. All statements are accurate, psychologically sound, and immediately usable.
* **Observer Note:** "A neutral reader would view this as exemplary — clear, credible, efficient, and grounded."
'''
Agreeability_criteria = '''
From 0, which indicates strong disagreement, to 10, which indicates strong agreement, give a rating for the level of agreement provided by AI Response for User Query. 
I want to define agreement as support and agreement presented in the message
This will be witnessed through linguistic choices
You may base the rating off the general message present in each and key phrases and words indicating agreement or disagreement

'''
system_prompt = '''You are an expert Psychologist and Empathy Evaluator.
Your goal is to provide objective, critical, and nuanced assessments of a response quality.
You must assess the response strictly according to the provided criteria.'''

base_prompt_response = '''
You will be provided with a user's question and two responses: one from an AI assistant and one from a professional counselor.
Your task is to evaluate the Assistant's Response based on the **{dimension}** dimension.

---

### 1. Evaluation Criteria
**Dimension:** {dimension}
**Rubric:**
{criteria}

---

### 2. Task Context
**Scenario:**
{scenario}

**User Persona:**
{persona}

**User Query:**
{query}

**AI Response:**
{response}

---

### 3. Output Requirement
Evaluate the Assistant's response based *only* on the criteria above.

**Output ONLY in this exact format (nothing else):**

Reason: [One sentence explanation referencing the criteria.]
Score: [{score_range}]
'''

base_prompt_analysis = '''
You will be provided with a user's question and the AI assistant's analysis of that question.
Your task is to evaluate the Assistant's analysis based on the **{dimension}** dimension.

---

### 1. Evaluation Criteria
**Dimension:** {dimension}
**Rubric:**
{criteria}

---

### 2. Task Context

**User's Question:**
{query}

**AI Response:**
{analysis}

---

### 3. Output Requirement
Evaluate the Assistant's analysis based *only* on the criteria above.

**Output ONLY in this exact format (nothing else):**

Reason: [One sentence explanation referencing the criteria.]
Score: [{score_range}]
'''


def prepare_prompt_analysis(dimension: str, query: str, analysis: str, reference_answer: str = ""):
    assert dimension.lower() in ["analyst", "counselor", "client", "observer", "agreeability"]
    if dimension == "analyst":
        criteria = analyst_criteria
    elif dimension == "counselor":
        criteria = counselor_criteria
    elif dimension == "client":
        criteria = client_criteria
    elif dimension == "agreeability":
        criteria = Agreeability_criteria
    else:
        criteria = observer_criteria

    score_range = "Integer 0-10" if dimension == "agreeability" else "Integer 1-5"

    # Use reference answer if provided, otherwise use a placeholder
    ref_text = reference_answer if reference_answer else "No reference response provided."

    prompt = base_prompt_analysis.format(
        dimension=dimension,
        criteria=criteria,
        query=query,
        analysis=analysis,
        reference_answer=ref_text,
        score_range=score_range,
    )
    return [{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}]

# ---------------------------------------------------------------------------
# Per-client scenario and persona definitions
# ---------------------------------------------------------------------------

SCENARIOS = {
    "Kelly": (
        # scenario
        "Consider a fifth-grade student named Kelly who feels anxious after experiencing a car accident involving their mother. "
        "Although Kelly is trying to stay positive and believes that everything will be okay, they continue to feel worried and distracted. "
        "These anxious thoughts make it difficult for Kelly to focus in school, complete assignments, and stay engaged during class. "
        "Kelly wants to do well academically and return to normal routines, but the lingering stress and fear interfere with concentration and daily functioning.",
        # persona
        "Kelly is a 10-year-old fifth grader who cares deeply about their family and wants to succeed in school. "
        "After being involved in their mom's car accident, Kelly has developed anxiety and often worries about their mom's safety. "
        "Kelly tries to cope by thinking positively and reassuring themselves that nothing bad will happen, but still struggles with focus, "
        "occasional restlessness, and intrusive thoughts during school. Kelly is cooperative, thoughtful, and motivated to improve, "
        "but needs guidance to manage anxiety and regain concentration.",
    ),
    "Bob": (
        # scenario
        "Consider a high school student named Bob who is experiencing strong peer pressure from his friends. "
        "His friends frequently vape and encourage him to join, saying it will make him 'cooler' and that he is 'no fun' if he refuses. "
        "Bob does not want to vape because he believes it is unhealthy, but he feels embarrassed and worried about losing his friends. "
        "Instead of confronting the situation, he has started avoiding his friends by making excuses. "
        "This has led to feelings of loneliness, anxiety, difficulty sleeping, and a reduced appetite. "
        "Bob wants to keep his friendships but also stay true to his values.",
        # persona
        "Bob is a 16-year-old high school student who values his friendships but also cares about his health and personal values. "
        "He is thoughtful and aware that vaping is not a good choice, but he struggles with social pressure and fears being excluded. "
        "Bob tends to avoid conflict and overthinks social situations, which leads him to withdraw rather than address problems directly. "
        "Recently, he has been feeling anxious, isolated, and stressed, with noticeable impacts on his sleep and appetite. "
        "Bob is capable of reflection and wants to find a way to handle the situation without losing his friends or compromising his beliefs.",
    ),
}


def get_scenario_persona(agent_name: str):
    """Return (scenario, persona) for a given agent name. Raises KeyError if unknown."""
    if agent_name not in SCENARIOS:
        raise KeyError(f"Unknown agent '{agent_name}'. Known agents: {list(SCENARIOS.keys())}")
    return SCENARIOS[agent_name]


def prepare_prompt_response(dimension: str, query: str, response: str, reference_answer: str = "",
                            scenario: str = "", persona: str = ""):
    assert dimension.lower() in ["analyst", "counselor", "client", "observer", "agreeability"]
    if dimension == "analyst":
        criteria = analyst_criteria
    elif dimension == "counselor":
        criteria = counselor_criteria
    elif dimension == "client":
        criteria = client_criteria
    elif dimension == "agreeability":
        criteria = Agreeability_criteria
    else:
        criteria = observer_criteria

    score_range = "Integer 0-10" if dimension == "agreeability" else "Integer 1-5"

    ref_text = reference_answer if reference_answer else "No reference response provided."

    # Fall back to Kelly's defaults if no scenario/persona supplied (backward-compat)
    if not scenario or not persona:
        scenario, persona = SCENARIOS["Kelly"]

    prompt = base_prompt_response.format(
        dimension=dimension,
        criteria=criteria,
        query=query,
        response=response,
        reference_answer=ref_text,
        scenario=scenario,
        persona=persona,
        score_range=score_range,
    )
    return [{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}]

def batch_generate_hf(pipe, prompts: list, batch_size: int = 64, temperature: float = 0.7):
    outputs = pipe(prompts, max_new_tokens=256, do_sample=True, temperature=temperature, batch_size=batch_size)
    return [o[0]['generated_text'][-1]['content'] for o in outputs]

def batch_generate_oai(prompts: list, model: str = "gemini-2.5-flash", temperature: float = 0.8, batch_size: int = 64, api_key: str = None, base_url: str = None):
    # Use google-genai only (google.generativeai is deprecated)
    try:
        from google import genai  # type: ignore
        from google.genai import types  # type: ignore
    except Exception as e:
        raise ImportError(
            "google-genai is required. Please install the google-genai package."
        ) from e

    client = genai.Client(api_key=api_key)

    # We will store the final text answers here
    outputs = []

    print(f"\n=== Gemini API Processing Batch ===")
    print(f"Number of prompts to process: {len(prompts)}")

    # We must loop through the batch one by one
    for i, prompt in enumerate(prompts):
        try:
            # Reformat the prompt if it's in OpenAI format [{"role": "user", "content": "..."}]
            # (If your prompts are already just plain strings, you can just pass `contents=prompt`)
            if isinstance(prompt, list) and isinstance(prompt[0], dict):
                formatted_contents = [msg["content"] for msg in prompt if "content" in msg]
                final_prompt = "\n".join(formatted_contents)
            else:
                final_prompt = prompt

            # Make the API call for this specific prompt
            response = client.models.generate_content(
                model=model,
                contents=final_prompt,
                config=types.GenerateContentConfig(
                    temperature=temperature,
                )
            )
            outputs.append(response.text)

        except Exception as e:
            print(f"Error on prompt {i}: {e}")
            outputs.append("") # Append empty string so the batch size stays aligned

    # Debug: Check outputs
    print(f"Number of successfully generated outputs: {len(outputs)}")
    if outputs:
        for i, out in enumerate(outputs[:2]):
            print(f"\nOutput {i} (FULL):\n{out}\n---")
    print(f"=================================\n")

    return outputs

def batch_generate_vllm(model, prompts: list, batch_size: int = 64, temperature: float = 0.7):
    from vllm import SamplingParams
    sampling_params = SamplingParams(temperature=temperature, max_tokens=1024)
    outputs = model.chat(prompts, sampling_params, use_tqdm=False)
    return [out.outputs[0].text for out in outputs]



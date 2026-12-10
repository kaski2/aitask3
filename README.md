# Assignment 3

This project uses two Google ADK agents to create and refine a small digital
drawing. The Painter uses drawing tools to edit a shared 200x200 pixel canvas.
After each Painter turn the Critic views the rendered image and gives actionable
feedback and decides whether another round is needed.

## Subject

The Painter's subject prompt is:

> Draw a simple, charming fox curled up asleep in a peaceful forest. Give the
> fox orange fur, pointy ears, a fluffy tail, closed eyes, and a peaceful
> expression. Surround it with a few evergreen trees, a simple forest floor.
> Keep the shapes bold and the details
> readable at 200x200 pixels.

## How it works

- ADK: A loopagent runs two llmagents: the painter and
  then Critic. The loop ends when the Critic determines the image to be satisfactory and calls exit_loop or
  after the maximum of 30 rounds.
- Multimodal feedback: At the beginning of each agents turn, the current
  canvas is attached to its model request as a PNG image.
- Drawing tools: The Painter can draw multi-point strokes, ellipses, and
  filled polygons. These tools were chosen to give the model the ability to draw lines, corners and rounded shapes. These should enable the model to draw most simple things it will be asked to draw.
- Feedback flow: The Critic returns with describing what
  works, what needs improvement, and concrete next actions. ADK stores the
  feedback in session state so the Painter can use it in the following round.
- Saved output: After each Painter turn, the canvas is saved as a numbered
  PNG. The tool calls are also saved in the conversation log.
- Model integration: Both agents use the Lehmus Gemma 4 31B model through
  ADK's litellm integration and its openai compatible endpoint.
- LoopAgent: It is implemented with a loopagent to give each agent a clear role and repeats the cycle until the critic is satisfied. ADK's built in orchestration keeps the turn order and stopping behaviour explicit.
## Requirements

Install the pinned dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

For macOS or Linux, activate the environment with:

```bash
source .venv/bin/activate
```

## Configuration and running

Create or edit a .env file in the project root and insert the relevant fields:

```dotenv
LEHMUS_API_KEY=your_rotated_api_key
MODEL_ID=model_id
API_BASE=api_base
```

Run the workflow:

```powershell
python main.py
```

By default, the output is written to artifacts/:

```text
artifacts/
  conversation.log
  images/
    round_001.png
    round_002.png
    ...
```

Choose a different output location with:

```powershell
python main.py --output-dir path\to\artifacts
```

Each run starts numbering at round_001.png and replaces existing files with
the same names in its output directory. Use a different output directory to
preserve results from a previous run. A saved round image appears after the
Painter completes that round.

## Observations

The Painter starts with a simple drawing of a curled up fox in a simple forest environment. The critic then wants more detail to the background to which the painter obliges but draws over the fox a little. Next the critic wants more detail to the fox. The painter then moves the face and tail a little. It leaves the old ears visible behind the fox. The critic however decided that was good enough. Otherwise each iteration became better than the last.


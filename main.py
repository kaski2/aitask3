from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from typing import Any
from uuid import uuid4

from canvas import CANVAS_SIZE, DigitalCanvas
from dotenv import load_dotenv
from google.adk.agents import LlmAgent, LoopAgent
from google.adk.models.lite_llm import LiteLlm
from google.adk.runners import InMemoryRunner
from google.adk.tools import exit_loop
from google.genai import types


load_dotenv(Path(__file__).with_name(".env"))

MODEL_ID = os.environ.get("MODEL_ID")
API_BASE = os.environ.get("API_BASE")
MAX_ROUNDS = 30
APP_NAME = "painter_critic"
USER_ID = "artist"
SUBJECT = (
    "Draw a simple, charming fox curled up asleep in a peaceful forest. Give "
    "the fox orange fur, pointy ears, a fluffy tail, closed eyes, and a peaceful "
    "expression. "
    "Surround it with a few evergreen trees, a simple forest floor."
    "Keep the shapes bold and the details "
    "readable at 200x200 pixels."
)


def build_artwork_loop(
    model: LiteLlm,
    canvas: DigitalCanvas,
    image_dir: Path,
) -> LoopAgent:
    round_counter = 0

    def draw_stroke(
        points: list[list[int]],
        color: str,
        width: int = 3,
    ) -> str:
        """Draw a connected, multi-point line or curve on the shared canvas."""
        return canvas.draw_stroke(points, color, width)

    def draw_ellipse(
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        fill: str | None = None,
        outline: str | None = None,
        width: int = 2,
    ) -> str:
        """Draw a filled or outlined ellipse inside the canvas bounds."""
        return canvas.draw_ellipse(x0, y0, x1, y1, fill, outline, width)

    def draw_polygon(
        points: list[list[int]],
        fill: str,
        outline: str | None = None,
        width: int = 2,
    ) -> str:
        """Draw a filled multi-sided shape such as a roof, cliff, or cloud."""
        return canvas.draw_polygon(points, fill, outline, width)

    def prepare_canvas_image(callback_context: Any) -> None:
        callback_context.state["canvas_image_pending"] = True

    def attach_canvas_image(
        callback_context: Any,
        llm_request: Any,
    ) -> None:
        if not callback_context.state.get("canvas_image_pending", False):
            return
        callback_context.state["canvas_image_pending"] = False
        round_number = int(callback_context.state.get("round_number", 0))
        llm_request.contents.append(
            types.Content(
                role="user",
                parts=[
                    types.Part(
                        text=(
                            f"Actual current {CANVAS_SIZE}x{CANVAS_SIZE} canvas image "
                            f"for artwork round {round_number or 1}:"
                        )
                    ),
                    types.Part(
                        inline_data=types.Blob(
                            mime_type="image/png",
                            data=canvas.png_bytes(),
                        )
                    ),
                ],
            )
        )

    def save_painter_round(callback_context: Any) -> None:
        nonlocal round_counter
        round_counter += 1
        image_path = image_dir / f"round_{round_counter:03d}.png"
        canvas.save(image_path)
        callback_context.state["round_number"] = round_counter
        print(f"[saved] {image_path}")

    painter = LlmAgent(
        name="painter",
        model=model,
        description="Creates and refines the shared digital painting with pixel drawing tools.",
        instruction=
        """You are the Painter in a visual collaboration. Create the requested
            artwork on the shared 200x200 canvas using your drawing tools; do not merely describe it.
            At the start of each turn, inspect the actual current canvas image provided to you.
            On the first round, establish the main scene and composition. On later rounds,
            preserve successful elements and use the Critic's latest feedback below to make visible,
            targeted improvements. Move from background to foreground. Use multiple drawing calls and meaningful shapes or strokes,
            not isolated pixels. Consider drawing outlines when necessary.
            For example, when you draw the same color elements on top of the same color background.
            If you need to redraw something in the background that is partially covered by foreground elements, do not erase the foreground elements.
            Coordinates are x/y pixels from 0 to 199. Points outside the canvas
            are clipped to its edges; keep points within bounds when possible.
            Drawing widths are clamped to the supported range of 1 to 24 pixels.

            Latest Critic feedback (empty on the first round):
            {critic_feedback?}

            When this turn is complete, briefly state what you drew or changed.""",
        tools=[draw_stroke, draw_ellipse, draw_polygon],
        before_agent_callback=prepare_canvas_image,
        before_model_callback=attach_canvas_image,
        after_agent_callback=save_painter_round,
    )

    critic = LlmAgent(
        name="critic",
        model=model,
        description="Visually evaluates each saved painting and decides whether to continue.",
        instruction=
        """You are the critic in a two-way visual collaboration. Your task is to inspect the image drawn by the
            painter agent and give concrete ideas for improvement.
            Only give feedback based on the image you see, not on the painter's description of what they drew.
            Work through improving the image from background to foreground. The painter CANNOT draw 
            behind elements. Focus on the background first, and once you have decided that the
            previous layer is good, you cannot go back to refine it further.
            Focus on basic drawing principles while keeping in mind your painter's limited toolset of:
            draw_polygon, draw_stroke, and draw_ellipses.
            
            Choose STOP only once the output is one coherent image with no clear path to improvement.
            If there are any remaining issues in the image you cannot choose STOP. Same for if the image hasn't changed
            from the previous one.
            If you choose CONTINUE, you must give at least one idea for improvement.
            Your feedback is passed to the Painter in the next iteration.
            If you choose STOP, call the provided exit_loop tool. Otherwise do not call it.
            """,
        tools=[exit_loop],
        output_key="critic_feedback",
        before_agent_callback=prepare_canvas_image,
        before_model_callback=attach_canvas_image,
    )

    return LoopAgent(
        name="artwork_iteration_loop",
        description="Runs Painter then Critic until the Critic stops or 30 rounds complete.",
        sub_agents=[painter, critic],
        max_iterations=MAX_ROUNDS,
    )


def _event_text(event: Any) -> list[str]:
    lines: list[str] = []
    content = event.content
    if content is None:
        return lines
    for part in content.parts or []:
        if part.text:
            lines.append(part.text)
        if part.function_call:
            call = part.function_call
            args = json.dumps(call.args or {}, ensure_ascii=False, default=str)
            lines.append(f"[tool call] {call.name}({args})")
        if part.function_response:
            response = part.function_response
            result = json.dumps(response.response or {}, ensure_ascii=False, default=str)
            lines.append(f"[tool result] {response.name}: {result}")
    return lines


async def run(output_dir: Path) -> None:
    api_key = os.environ.get("LEHMUS_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Set LEHMUS_API_KEY in the environment before running the artwork workflow."
        )

    model = LiteLlm(
        model=f"openai/{MODEL_ID}",
        api_base=API_BASE,
        api_key=api_key,
    )
    image_dir = output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    conversation_path = output_dir / "conversation.log"
    canvas = DigitalCanvas(size=CANVAS_SIZE)
    root_agent = build_artwork_loop(model, canvas, image_dir)
    runner = InMemoryRunner(agent=root_agent, app_name=APP_NAME)
    session_id = str(uuid4())
    await runner.session_service.create_session(
        app_name=APP_NAME,
        user_id=USER_ID,
        session_id=session_id,
        state={"round_number": 0, "critic_feedback": ""},
    )

    with conversation_path.open("w", encoding="utf-8") as log:
        log.write(f"Subject: {SUBJECT}\n")
        log.write(f"Canvas: {CANVAS_SIZE}x{CANVAS_SIZE}\n\n")
        log.write(f"USER: {SUBJECT}\n\n")
        async for event in runner.run_async(
            user_id=USER_ID,
            session_id=session_id,
            new_message=types.Content(
                role="user",
                parts=[types.Part(text=SUBJECT)],
            ),
        ):
            lines = _event_text(event)
            if not lines:
                continue
            author = event.author or "workflow"
            for line in lines:
                entry = f"{author}: {line}"
                print(entry)
                log.write(entry + "\n")
            log.flush()

    print(f"\nImages: {image_dir.resolve()}")
    print(f"Conversation log: {conversation_path.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the ADK Painter-Critic iterative drawing workflow."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts"),
        help="Directory for round images and the conversation log (default: artifacts).",
    )
    args = parser.parse_args()
    asyncio.run(run(args.output_dir))


if __name__ == "__main__":
    main()

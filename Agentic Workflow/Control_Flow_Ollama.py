import argparse
import concurrent.futures
import os
import textwrap
from html import escape
from pathlib import Path

import requests
from dotenv import load_dotenv
from pydantic import BaseModel, Field

# The following imports are used for sending emails, but they are not currently utilized in the code above. They can be removed if email functionality is not needed.
import mimetypes
import smtplib
import ssl
from email.message import EmailMessage


load_dotenv()


# Pydantic uses this model to describe and validate Ollama's review response.
class Evaluation(BaseModel):
    needs_improvement: bool = Field(
        description="Whether the draft needs to be improved"
    )
    feedback: str = Field(description="Specific feedback for improving the draft")


def save_file(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")
    print(f"Saved '{path}'.")

def send_final_email(
    article: str,
    linkedin_post: str,
    attachments: list[Path],
    output_prefix: str,
) -> None:
    sender = os.getenv("GMAIL_ADDRESS", "").strip()
    app_password = "".join(os.getenv("GMAIL_APP_PASSWORD", "").split())
    recipient = os.getenv("GMAIL_RECIPIENT", "").strip() or sender

    if not sender or not app_password:
        raise ValueError(
            "Set GMAIL_ADDRESS and GMAIL_APP_PASSWORD in your .env file."
        )

    message = EmailMessage()
    message["Subject"] = f"Final article: {output_prefix}"
    message["From"] = sender
    message["To"] = recipient
    message.set_content(
        f"Final article:\n\n{article}\n\n"
        f"LinkedIn post:\n\n{linkedin_post}\n"
    )

    for path in attachments:
        content_type, _ = mimetypes.guess_type(path.name)
        content_type = content_type or "application/octet-stream"
        main_type, sub_type = content_type.split("/", maxsplit=1)
        message.add_attachment(
            path.read_bytes(),
            maintype=main_type,
            subtype=sub_type,
            filename=path.name,
        )

    with smtplib.SMTP("smtp.gmail.com", 587, timeout=30) as server:
        server.ehlo()
        server.starttls(context=ssl.create_default_context())
        server.ehlo()
        server.login(sender, app_password)
        server.send_message(message)

    print(f"Final email sent to {recipient}.")

def read_examples(directory: Path, extensions: tuple[str, ...]) -> list[str]:
    if not directory.is_dir():
        print(f"Note: '{directory}' was not found; continuing without style examples.")
        return []

    examples = [
        path.read_text(encoding="utf-8")
        for path in sorted(directory.iterdir())
        if path.is_file() and path.suffix.lower() in extensions
    ]
    if not examples:
        print(f"Note: No style examples found in '{directory}'.")
    return examples


def format_examples(examples: list[str]) -> str:
    return "\n\n".join(
        f"<example-{index}>\n{example}\n</example-{index}>"
        for index, example in enumerate(examples, start=1)
    )


def ollama_generate(prompt: str, output_schema: dict | None = None) -> str:
    url = os.getenv("OLLAMA_URL", "").strip()
    if not url or url.lower() == "none":
        url = "http://localhost:11434/api/generate"

    model = os.getenv("OLLAMA_MODEL", "").strip()
    if not model or model.lower() == "none":
        model = "llama3.2"

    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
    }
    if output_schema is not None:
        # Ollama uses this JSON Schema to guide the shape of its response.
        payload["format"] = output_schema

    response = requests.post(url, json=payload, timeout=300)
    response.raise_for_status()

    response_data = response.json()
    generated_text = response_data.get("response")
    if not isinstance(generated_text, str):
        raise ValueError("Ollama response did not contain generated text.")
    return generated_text.strip()


def generate_article_draft(
    outline: str,
    example_posts: list[str],
    existing_draft: str | None = None,
    feedback: str | None = None,
) -> str:
    print("Generating article draft...")
    examples_text = format_examples(example_posts) or "No example posts provided."

    # The first pass creates a draft; later passes use the evaluator's feedback.
    if existing_draft and feedback:
        task = f"""
Revise the existing blog post draft using the feedback below.

<existing-draft>
{existing_draft}
</existing-draft>

<feedback>
{feedback}
</feedback>
"""
    else:
        task = "Write a new detailed blog post based on the outline below."

    prompt = f"""
You are an expert educational blog author. Write clearly and informatively
for both technical and non-technical readers. Avoid marketing language and
unnecessary jargon.

{task}

<outline>
{outline}
</outline>

Past posts by the author (use only as style examples; do not reuse their content):
<example-posts>
{examples_text}
</example-posts>

Return only the blog post in raw Markdown. Do not add an introduction about
your answer or wrap the Markdown in a code fence.
"""
    return ollama_generate(prompt)


def evaluate_article_draft(draft: str, outline: str) -> Evaluation:
    print("Evaluating article draft...")
    prompt = f"""
Evaluate the blog post against its outline and the following criteria:
- Is it informative, clear, and easy to read?
- Is it well structured and organized?
- Is it engaging without being needlessly wordy?
- Does it cover the important points in the outline?

<outline>
{outline}
</outline>

<draft>
{draft}
</draft>

Set needs_improvement to true if meaningful changes are needed. Give
actionable feedback. If no meaningful changes are needed, set it to false.
"""
    generated_json = ollama_generate(prompt, Evaluation.model_json_schema())
# The schema guides Ollama; Pydantic checks the JSON it actually returned.
    return Evaluation.model_validate_json(generated_json)


def generate_linkedin_post(article: str, example_posts: list[str]) -> str:
    print("Generating LinkedIn post...")
    examples_text = format_examples(example_posts) or "No example posts provided."
    prompt = f"""
Create one informative and engaging LinkedIn post that captures the main
ideas of this blog article. Use the example posts only as style references;
do not reuse their content.

<article>
{article}
</article>

<example-posts>
{examples_text}
</example-posts>

Return only the LinkedIn post.
"""
    return ollama_generate(prompt)


def generate_thumbnail_svg(article: str, output_path: Path) -> None:
    # This is a local SVG template, not an image generated by Ollama.
    title = next(
        (
            line.lstrip("#").strip()
            for line in article.splitlines()
            if line.strip()
        ),
        "New article",
    )
    title_lines = textwrap.wrap(title, width=34, max_lines=3, placeholder="...")
    title_svg = "\n".join(
        f'<tspan x="84" dy="{0 if index == 0 else 64}">{escape(line)}</tspan>'
        for index, line in enumerate(title_lines)
    )
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="630" viewBox="0 0 1200 630">
  <defs>
    <linearGradient id="background" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#14213d"/>
      <stop offset="100%" stop-color="#2a6f97"/>
    </linearGradient>
  </defs>
  <rect width="1200" height="630" fill="url(#background)"/>
  <circle cx="1050" cy="110" r="220" fill="#ffffff" opacity="0.08"/>
  <circle cx="1100" cy="570" r="250" fill="#90e0ef" opacity="0.12"/>
  <text x="84" y="130" fill="#90e0ef" font-family="Arial, sans-serif"
        font-size="26" font-weight="700" letter-spacing="4">NEW ARTICLE</text>
  <text x="84" y="270" fill="#ffffff" font-family="Arial, sans-serif"
        font-size="54" font-weight="700">{title_svg}</text>
  <rect x="84" y="520" width="120" height="8" rx="4" fill="#90e0ef"/>
</svg>
"""
    output_path.write_text(svg, encoding="utf-8")
    print(f"Saved local SVG thumbnail to '{output_path}'.")


def run_workflow(
    outline: str,
    max_cycles: int,
    output_prefix: str,
    output_dir: Path,
) -> None:
    if not outline.strip():
        raise ValueError("The outline text cannot be empty.")
    if max_cycles < 1:
        raise ValueError("The maximum cycle count must be at least 1.")

    output_dir.mkdir(parents=True, exist_ok=True)
    project_dir = Path(__file__).resolve().parent
    article_examples = read_examples(project_dir / "example_posts", (".md", ".mdx"))
    linkedin_examples = read_examples(
        project_dir / "example_linkedin_posts", (".txt",)
    )

    draft = None
    feedback = None

    for cycle in range(1, max_cycles + 1):
        # Drafting and evaluation depend on each other, so these steps are sequential.
        print(f"\nDraft/evaluation cycle {cycle} of {max_cycles}")
        draft = generate_article_draft(
            outline,
            article_examples,
            existing_draft=draft,
            feedback=feedback,
        )
        print("\nGenerated blog post draft:\n")
        print(draft)

        evaluation = evaluate_article_draft(draft, outline)
        print("\nEvaluation result:")
        print(evaluation.model_dump_json(indent=2))

        if not evaluation.needs_improvement:
            break
        if cycle == max_cycles:
            print("Reached the automatic cycle limit.")
            break
        feedback = evaluation.feedback

    assert draft is not None
    print("\nYour feedback on the final article:")
    print("-----------------------------------")
    print("Press ENTER to follow the evaluation results.")
    print("Type 'accept' to keep the article as-is.")
    print("Otherwise, enter feedback for one final revision.")
    print("-----------------------------------")
    user_feedback = input("Your feedback: ").strip()

    if user_feedback.lower() == "accept":
        evaluation.needs_improvement = False
    elif user_feedback:
        evaluation.needs_improvement = True
        evaluation.feedback = user_feedback

    # Apply the evaluator's or user's feedback once; do not prompt again.
    if evaluation.needs_improvement:
        draft = generate_article_draft(
            outline,
            article_examples,
            existing_draft=draft,
            feedback=evaluation.feedback,
        )
        print("\nFinal revised blog post draft:\n")
        print(draft)

        evaluation = evaluate_article_draft(draft, outline)
        print("\nFinal evaluation result:")
        print(evaluation.model_dump_json(indent=2))

    thumbnail_path = output_dir / f"{output_prefix}_thumbnail.svg"
    linkedin_path = output_dir / f"{output_prefix}_linkedin_post.txt"
    draft_path = output_dir / f"{output_prefix}_draft.md"

    # These independent tasks run at the same time in separate worker threads.
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        future_thumbnail = executor.submit(generate_thumbnail_svg, draft, thumbnail_path)
        future_linkedin = executor.submit(
            generate_linkedin_post, draft, linkedin_examples
        )
        linkedin_post = future_linkedin.result()
        future_thumbnail.result()

    save_file(linkedin_path, linkedin_post)
    save_file(draft_path, draft)

    send_final_email(
    article=draft,
    linkedin_post=linkedin_post,
    attachments=[draft_path, linkedin_path, thumbnail_path],
    output_prefix=output_prefix,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate and evaluate a blog article locally with Ollama."
    )
    parser.add_argument(
        "outline",
        help="Outline text to use for generating the article; quote it if it has spaces",
    )
    parser.add_argument(
        "--max-cycles",
        type=int,
        default=3,
        help=(
            "Maximum automatic draft/evaluation rounds before human review "
            "(default: 3)"
        ),
    )
    parser.add_argument(
        "--output-prefix",
        default="generated_article",
        help="Prefix for the generated files (default: generated_article)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path.cwd(),
        help="Directory for generated files (default: current directory)",
    )
    args = parser.parse_args()

    if args.max_cycles < 1:
        parser.error("--max-cycles must be at least 1")
    if (
        not args.output_prefix
        or Path(args.output_prefix).name != args.output_prefix
        or args.output_prefix in {".", ".."}
    ):
        parser.error("--output-prefix must be a filename prefix, not a path")

    # Pass the outline text directly; no outline file needs to be read.
    run_workflow(
        args.outline,
        args.max_cycles,
        args.output_prefix,
        args.output_dir.resolve(),
    )


if __name__ == "__main__":
    main()

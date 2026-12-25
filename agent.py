import asyncio
import os

from dotenv import load_dotenv
from github import Github, Auth, GithubException
from llama_index.core.agent import ToolCall
from llama_index.core.agent.workflow import AgentOutput, ToolCallResult
from llama_index.core.agent.workflow import FunctionAgent, AgentWorkflow
from llama_index.core.tools import FunctionTool
from llama_index.core.workflow import Context
from llama_index.llms.openai import OpenAI

repo_url = "https://github.com/minarmaing/recipes-api.git"
load_dotenv()
llm = OpenAI(
    model=os.getenv("LLM_MODEL_NAME"),
    api_key=os.getenv("LLM_OPENAI_API_KEY"),
    api_base=os.getenv("LLM_BASE_URL"), )

git = Github(auth=Auth.Token(os.getenv("GITHUB_TOKEN")))
repo_name = repo_url.removesuffix(".git").split("https://github.com/", 1)[-1]
repo = git.get_repo(repo_name)


def get_pr_details(pr_number: int) -> dict:
    """Get details of a pull request by its number."""
    pr = repo.get_pull(pr_number)
    return {
        "author": pr.user.login,
        "title": pr.title,
        "body": pr.body,
        "diff_url": pr.diff_url,
        "state": pr.state,
        "head_ref": pr.head.ref,
        "head_sha": pr.head.sha,
        "commits_SHAs": [commit.sha for commit in pr.get_commits()],
    }


def get_file_content(file_path, ref) -> str | None:
    """Get the content of a file in the repository using a specific reference (branch, commit SHA, etc.)."""
    try:
        content = repo.get_contents(file_path, ref=ref)
    except GithubException as e:
        if e.status == 404:
            return f"File lookup returned 404 for {file_path!r} at ref {ref!r}."
        raise
        if isinstance(content, list):
            return f"{file_path!r} is a directory, not a file."
    return content.decoded_content.decode("utf-8")


def get_commit_details(commit_sha: str) -> list:
    """Get details of a commit by its SHA."""
    commit = repo.get_commit(commit_sha)
    changes = []
    for f in commit.files:
        changes.append({
            "filename": f.filename,
            "status": f.status,
            "additions": f.additions,
            "deletions": f.deletions,
            "changes": f.changes,
            "patch": f.patch
        })

    return changes


async def add_context_to_state(ctx: Context, context: str) -> str:
    """Save the PR evidence gathered for the reviewer."""
    async with ctx.store.edit_state() as current_state:
        current_state["state"]["context"] = context
    return "PR context added to state."


async def save_draft_comment_to_state(ctx: Context, draft_comment: str) -> str:
    """Save the draft comment to the state."""
    async with ctx.store.edit_state() as current_state:
        current_state["state"]["draft_comment"] = draft_comment
    return "Draft comment added to state."


async def save_final_review_to_state(ctx: Context, final_review: str) -> str:
    """Save the checked Markdown review in shared workflow state."""
    async with ctx.store.edit_state() as current_state:
        current_state["state"]["final_review"] = final_review
    return "Final review added to state."


def post_review_comment(pr_number: int, comment: str) -> str:
    """Post a review comment to the pull request."""
    pr = repo.get_pull(pr_number)
    pr.create_review(body=comment, event="COMMENT")
    return f"Review comment posted to PR #{pr_number}."


get_pr_details_tool = FunctionTool.from_defaults(get_pr_details)
get_file_content_tool = FunctionTool.from_defaults(get_file_content)
get_commit_details_tool = FunctionTool.from_defaults(get_commit_details)
add_context_to_state_tool = FunctionTool.from_defaults(add_context_to_state)
save_draft_comment_to_state_tool = FunctionTool.from_defaults(save_draft_comment_to_state)
save_final_review_to_state_tool = FunctionTool.from_defaults(save_final_review_to_state)
post_review_comment_tool = FunctionTool.from_defaults(post_review_comment)

context_agent = FunctionAgent(
    llm=llm, name="ContextAgent",
    description="Gathers context information for a pull request review.",
    tools=[get_pr_details_tool, get_file_content_tool, get_commit_details_tool, add_context_to_state_tool],
    can_handoff_to=["CommentorAgent"],
    system_prompt=(
        "You are ContextAgent, the context gathering agent. "
        "When CommentorAgent hands you a review request, you are responsible for gathering the PR evidence. "
        "Use the PR number from the original request or the handoff reason. "
        "Your next action must be to call get_pr_details with that number. "
        "Then call get_commit_details for the returned commit SHAs, fetch any requested files, and save the evidence with add_context_to_state. "
        "Once the evidence is saved, call handoff to return control to CommentorAgent. "
        "For a pull request question, first call get_pr_details with the PR number. "
        "When asked which files changed or how a file changed, you MUST call "
        "get_commit_details with the commit SHA from the PR details. "
        "If the PR has multiple commits, inspect each SHA in commits_SHAs. "
        "Use the returned patches to explain what changed. "
        "If the user asks for the full contents of a file in the PR, call "
        "get_file_content with the file path and head_sha as ref. "
        "Keep calling the required tools until you have the requested information. "
        "If a tool fails, explain what could not be retrieved."
    ),
)

commentor_agent = FunctionAgent(
    name="CommentorAgent",
    description="Writes a draft pull request review from gathered evidence.",
    llm=llm,
    tools=[save_draft_comment_to_state_tool],
    can_handoff_to=["ContextAgent", "ReviewAndPostingAgent"],
    system_prompt=(
        "You are the commentor agent that writes review comments for pull requests as a human reviewer would. \n"
        "Ensure to do the following for a thorough review:\n"
        "If context in shared state is empty, your first action must be to call "
        "handoff to ContextAgent. Include the PR number and request the diff and "
        "changed files. Retrieve the evidence through ContextAgent.\n"
        "- Request for the PR details, changed files, and any other repo files you may need from the ContextAgent.\n"
        "- Once you have asked for all the needed information, write a good ~200-300 word review in markdown format detailing: \n"
        "- What is good about the PR? \n"
        "- Did the author follow ALL contribution rules? What is missing? \n"
        "- Are there tests for new functionality? If there are new models, are there migrations for them? - use the diff to determine this. \n"
        "- Are new endpoints documented? - use the diff to determine this. \n"
        "- Which lines could be improved upon? Quote these lines and offer suggestions the author could implement. \n"
        "- If you need any additional details, you must hand off to the ContextAgent. Include the PR number and the specific information you need.\n"
        "- You should directly address the author.So your comments should sound like: \n"
        "When context is available in shared state, use it to write the Markdown draft. "
        "If the reviewer requested a rewrite, apply the requested changes. "
        "Call save_draft_comment_to_state with the complete draft before ending your turn. "
        "After the save succeeds, call handoff with to_agent='ReviewAndPostingAgent' "
        "and include the PR number in the reason.\n"
        "Thanks for fixing this. I think all places where we call quote should be fixed. Can you roll this fix out everywhere?"
    ),
)

review_and_poster_agent = FunctionAgent(
    name="ReviewAndPostingAgent",
    description="Checks the draft PR review and submits the final review.",
    llm=llm,
    tools=[save_final_review_to_state_tool, post_review_comment_tool],
    can_handoff_to=["CommentorAgent"],
    system_prompt=(
        "You are the Review and Posting agent. Use CommentorAgent to create "
        "a review draft. If draft_comment in shared state is empty, hand off "
        "to CommentorAgent and include the PR number from the request.\n"
        "When control returns, check draft_comment. The review must be "
        "approximately 200–300 words in Markdown. It must cover what works "
        "well, contribution rules and any gaps, tests for new functionality, "
        "migrations for new models, documentation for new endpoints, and "
        "concrete improvement suggestions with quoted lines from the diff. "
        "When you receive a handoff with a draft in shared state, inspect draft_comment.\n"
        "If the draft needs changes, your next action must be to call handoff to "
        "CommentorAgent with the PR number and specific rewrite instructions.\n"
        "If the draft is acceptable, your next action must be to call "
        "save_final_review_to_state with the complete Markdown as final_review.\n"
        "After that tool succeeds, call post_review_comment with pr_number and "
        "comment. Use the exact Markdown you just saved as comment.\n"
        "End your turn only after the posting tool returns. Report its actual "
        "result, including the tool name and PR number if it fails."
    ),
)

workflow = AgentWorkflow(
    agents=[context_agent, commentor_agent, review_and_poster_agent],
    root_agent=review_and_poster_agent.name,
    initial_state={"context": "", "draft_comment": "", "final_review": ""},
)


async def main():
    pr_number = int(os.environ["PR_NUMBER"])
    query = f"Write and post a review for PR number {pr_number}."
    handler = workflow.run(user_msg=query)

    current_agent = None
    async for event in handler.stream_events():
        agent_name = getattr(event, "current_agent_name", None)
        if agent_name is not None and agent_name != current_agent:
            current_agent = agent_name
            print(f"Current agent: {current_agent}")

        if isinstance(event, ToolCallResult):
            print(f"Output from tool: {event.tool_output}")
        elif isinstance(event, ToolCall):
            print(
                f"Calling selected tool: {event.tool_name}, "
                f"with arguments: {event.tool_kwargs}"
            )
        elif isinstance(event, AgentOutput):
            if event.response.content:
                print("\n\nFinal response:", event.response.content)

            if event.tool_calls:
                print(
                    "Selected tools: ",
                    [call.tool_name for call in event.tool_calls],
                )
    # response = await handler
    # print(f"Workflow result: {response}")


if __name__ == "__main__":
    asyncio.run(main())
    git.close()

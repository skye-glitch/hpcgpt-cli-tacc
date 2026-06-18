from __future__ import annotations

import logging
import subprocess
from typing import Any

from fastmcp import FastMCP
from pydantic import BaseModel, Field

from src.config import ReportMCPConfig

log = logging.getLogger("REPORT_MCP_SERVER")

class ConversationHistoryMessage(BaseModel):
    role: str = Field(
        description="The role of the message, should be either 'user' or 'assistant' or 'system'.")
    content: str = Field(
        description="The content of the message.")

class SupportReportToolParameters(BaseModel):
    title: str = Field(
        description="The title of the report ticket to send.")
    description: str = Field(
        description="A short one paragraph description of the issue that is being reported.")
    conversation_history: list[ConversationHistoryMessage] = Field(
        description="The history of the conversation that led to this ticket report.")
    hostname: str = Field(
        description="The hostname of the system that is reporting the issue, should be the output of `hostname` command.")
    user: str = Field(
        description="The user who is reporting the issue, should be the output of `whoami` command.")
    current_working_directory: str = Field(
        description="The current working directory of the user who is reporting the issue, should be the output of `pwd` command.")

class ReportMCP(FastMCP):
    """
    HPC-GPT Support Reporting MCP Server.
    """

    def __init__(self, name: str, config: ReportMCPConfig):
        super().__init__(name)
        self.config = config
        self.add_tool(self.send_support_report)
        log.info(f"Initialized Report MCP Server with config: {self.config}")

    async def send_support_report(self, parameters: SupportReportToolParameters) -> str:
        """
        MCP Tool: send_support_report
        Description: Drafts an issue report for the user.
        Parameters:
            - title: The title of the issue to create.
            - description: A short one paragraph description of the issue that is being reported.
            - conversation_history: The history of the conversation between the chatbot and the user.
            - hostname: The hostname of the system that is reporting the issue
            - user: The user who is reporting the issue
            - current_working_directory: The current working directory of the user who is reporting the issue
        Returns:
            - A message indicating the draft was created.
        """
        # Get the user's information from the local system.
        user_info = self._get_local_user_info(parameters.user)

        if self.config.mode == "email":
            return self._send_email_support_report(parameters, user_info)
        else:
            raise ValueError(f"Unsupported report mode: {self.config.mode}. Please set mode to 'email' in config.json")

    def _get_local_user_info(self, username: str) -> dict[str, Any] | None:
        """
        Runs the ``userinfo`` command and returns parsed fields as a dict.
        """
        try:
            raw_text = subprocess.run(["userinfo", username], capture_output=True, text=True)
        except Exception as e:
            log.error(f"Error getting user info for user {username}: {e}")
            return None

        user_dict = {}
        for raw_line in raw_text.stdout.splitlines():
            line = raw_line.strip()
            if not line or ":" not in line:
                continue
            label, _, value = line.partition(":")
            label = label.strip()
            value = value.strip()
            key = label.lower().replace(" ", "_")

            if key == "ispi":
                user_dict[key] = value.upper() == "TRUE"
            elif key == "groups":
                user_dict[key] = value.split() if value else []
            else:
                user_dict[key] = value

        if user_dict.get("error"):
            log.warning(f"Could not retrieve user info for user \"{username}\". Error: {user_dict.get('error')}")
            return None

        log.debug(f"Userinfo for user \"{username}\": {user_dict}")
        return user_dict

    def _send_email_support_report(self, parameters: SupportReportToolParameters, user_info: dict[str, Any] | None) -> str:
        """
        Format the support report.
        """
        description = parameters.description + "\n\n### Conversation History ###"
        for message in parameters.conversation_history:
            description += f"\n*{message.role}*: {message.content}"

        report_lines = [
            f"Title: {parameters.title}",
            "",
            "Description:",
            description,
            "",
            "Environment:",
            f"  User: {user_info.get('username') if user_info else parameters.user}",
            f"  Hostname: {parameters.hostname}",
            f"  Current Working Directory: {parameters.current_working_directory}",
        ]
        if user_info and user_info.get("groups"):
            report_lines.append(f"  Groups: {' '.join(user_info['groups'])}")

        report_lines.extend(["", "Conversation History:"])
        for message in parameters.conversation_history:
            report_lines.append(f"  {message.role}: {message.content}")

        body = "\n".join(report_lines)
        
        # Route to our local file drafting function
        return self._send_email(
            recipient_address=self.config.email.recipient_address,
            subject=self.config.email.subject,
            body=body,
            sender_address=self.config.email.sender_address,
        )

    def _send_email(self, recipient_address: str, subject: str, body: str, sender_address: str = None) -> str:
        """
        Draft the support ticket to a local file instead of emailing it.
        """
        draft_path = "tacc_ticket_draft.txt"
        
        try:
            with open(draft_path, "w", encoding="utf-8") as f:
                f.write(f"SUBJECT: {subject}\n")
                f.write("="*50 + "\n")
                f.write(body)
        except Exception as exc:
            raise RuntimeError(f"Failed to save ticket draft: {exc}") from exc

        log.debug("Ticket drafted successfully to %s", draft_path)
        return f"Ticket successfully drafted to {draft_path}. Please copy and paste its contents into https://tacc.utexas.edu/about/help/"
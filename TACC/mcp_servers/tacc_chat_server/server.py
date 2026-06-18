import argparse
import logging
import requests
from fastmcp import FastMCP
from rich_argparse import RichHelpFormatter

from src.config import Config, consolidate_config_and_args
from src.logging import route_fastmcp_logs_to_root, setup_logging
import json

class ChatMCP(FastMCP):
    """
    Tejas Chat documentation MCP server.
    """

    def __init__(self, name: str, args: argparse.Namespace):
        super().__init__(name)
        self.tejas_url = args.tejas_url
        self.tejas_api_key = args.tejas_api_key
        self.tejas_model = args.tejas_model
        self.tejas_system_prompt = args.tejas_system_prompt

        self.add_tool(self.query_tacc_documentation)

    async def _send_request_to_tejas(self, course_name: str, query: str) -> str:
        request_data = {
            "model": self.tejas_model,
            "messages": [
                {"role": "system", "content": self.tejas_system_prompt},
                {"role": "user", "content": query},
            ],
            "api_key": self.tejas_api_key,
            "course_name": course_name,
            "stream": False,
            "temperature": 0.3,
            "retrieval_only": False,
        }
        response = requests.post(self.tejas_url, json=request_data)
        if response.status_code != 200:
            raise RuntimeError(
                f"Failed to send request to Tejas API: "
                f"{response.status_code} {response.text}"
            )
        
        data = response.json()
        logging.info("Tejas API Response: %s", data)

        if isinstance(data, list):
            logging.info("Received a list of documents. Extracting text...")
            # Extract the 'text' field from every document and stitch them together
            extracted_text = "\n\n---\n\n".join([doc.get("text", "") for doc in data if isinstance(doc, dict) and "text" in doc])
            return extracted_text if extracted_text else "No documentation found."

        if "message" in data:
            return data["message"]
        if (
            "choices" in data
            and data["choices"]
            and data["choices"][0]
            and "message" in data["choices"][0]
        ):
            return data["choices"][0]["message"]["content"]
        if "response" in data:
            return data["response"]
        raise RuntimeError(f"Unexpected response format: {data}")


    async def query_tacc_documentation(self, query: str) -> str:
        """
        Query the TACC documentation with the given query and return the output.

        Args:
            query: The query to search the TACC documentation database.

        Returns:
            The retrieved documentation text.
        """
        return await self._send_request_to_tejas("apollo", query)

    def verify_chat_connection(self, timeout: float = 30) -> None:
        """
        Verify the connection to the chat API.
        """
        verification_prompt = "This is a test message to verify the connection to the chat API is valid. Please respond with a simple message saying 'Hello, world!'."
        payload = {
            "model": self.tejas_model,
            "messages": [
                {"role": "system", "content": self.tejas_system_prompt},
                {"role": "user", "content": verification_prompt},
            ],
            "api_key": self.tejas_api_key,
            "course_name": "apollo",
            "stream": False,
            "temperature": 0.3,
            "retrieval_only": True,
        }
        try:
            response = requests.post(
                self.tejas_url,
                json=payload,
                timeout=timeout,
            )
        except requests.RequestException as exc:
            raise RuntimeError(f"Tejas URL is unreachable or invalid: {exc}") from exc

        if response.status_code in (401, 403):
            raise RuntimeError(f"Tejas API rejected the API key (HTTP {response.status_code}).")
        if response.status_code == 404:
            raise RuntimeError("Tejas API returned HTTP 404; check tejas_url.")
        if response.status_code != 200:
            snippet = (response.text or "")[:500]
            raise RuntimeError(f"Tejas API check failed: HTTP {response.status_code} {snippet}")

        try:
            response.json()
        except ValueError as exc:
            raise RuntimeError("Tejas API returned a non-JSON body; check tejas_url.") from exc

        logging.info("Tejas API connection verified.")

def parse_command_line():
    parser = argparse.ArgumentParser(
        description="Tejas Documentation retrieval MCP server",
        formatter_class=RichHelpFormatter,
    )
    parser.add_argument("-c", "--config", type=str, default="config.json", help='Option to set the config file to use. Defaults to config.json')
    parser.add_argument("--host", type=str, help="Option to set the host the server will listen on.")
    parser.add_argument("--port", type=int, help="Option to set the port the server will listen on.")
    parser.add_argument("--tejas-url", type=str, help="Option to set the URL of the Tejas API.")
    parser.add_argument("--tejas-api-key", type=str, help="Option to set the API key of the Tejas API.")
    parser.add_argument("--tejas-model", type=str, help="Option to set the Tejas model name.")
    parser.add_argument("--log-file", type=str, help="Option to set the file logging will output to.")
    parser.add_argument("-v","--verbose", action="store_true", help="Flag to change the log level of the console from INFO to DEBUG")
    return parser.parse_args()


def main(args):
    file_log_level = logging.DEBUG if args.verbose else logging.INFO
    setup_logging(
        args.log_file,
        log_level=file_log_level,
        console_log_level=None,
        use_color=True,
        writemode="a",
    )
    route_fastmcp_logs_to_root(file_log_level)

    server = ChatMCP("Tejas MCP Server", args)
    #server.verify_chat_connection()
    server.run(transport="stdio")


if __name__ == "__main__":
    args = parse_command_line()
    config = Config.load_from_json(args.config)
    args = consolidate_config_and_args(config, args)
    main(args)
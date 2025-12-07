# Import the Agent framework from openai-agents SDK
import os
import asyncio
from agents import Agent, Runner, function_tool
from agents.mcp import MCPServerStdio
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import List
import requests
import json

# Load environment variables
load_dotenv()

# Define the data models
class SubQuery(BaseModel):
    query: str = Field(description="A specific relevant sub-query generated from the main topic")

class SubQueries(BaseModel):
    subqueries: List[SubQuery] = Field(description="A list of relevant sub-queries generated from the main topic")



# Define the Serper search tool
@function_tool
def web_search(query: str) -> str:
    """
    Search the web for information using Serper API.
    Returns the search results as a string.
    """
    url = "https://google.serper.dev/search"
    payload = json.dumps({"q": query})
    headers = {
        'X-API-KEY': os.getenv('SERPER_API_KEY'),
        'Content-Type': 'application/json'
    }
    
    try:
        response = requests.request("POST", url, headers=headers, data=payload)
        return response.text
    except Exception as e:
        return f"Error searching web: {str(e)}"

async def generate_sub_queries(query):
    query_agent = Agent(
        name="query_agent",
        instructions="""You are an expert English professor and research methodology specialist with extensive experience in formulating precise search queries.

Your task is to analyze the user's input query, deeply understand its context and intent, and generate exactly 5 relevant sub-queries. These sub-queries must be designed to facilitate deep research by:
1. Breaking down complex topics into specific areas of investigation.
2. Uncovering hidden aspects or related concepts.
3. Ensuring a comprehensive exploration of the subject matter.

You must generate exactly 5 high-quality sub-queries.""",
        output_type=SubQueries,
        model="gpt-4o-mini"
    )
    
    result = await Runner.run(query_agent, input=query)
    return result.final_output

async def search_queries(queries: List[str]):
    """
    Takes a list of query strings, runs a search agent for each, 
    and returns the gathered results.
    Uses Serper (custom web_search) and Playwright MCP for comprehensive research.
    """
    # Setup regular tools list
    agent_tools = [web_search]
    # Playwright MCP Server configuration
    playwright_params = {"command": "npx", "args": ["@playwright/mcp@latest"]}
    
    # Setup MCP servers list
    agent_mcp_servers = []
    playwright_mcp_server = None  # Track the server instance
    
    # Add Playwright MCP server if available
    # Note: Only initialize if needed (optional - can be removed if you don't need MCP)
    try:
        # Create MCP server instance for the agent
        playwright_mcp_server = MCPServerStdio(
            params=playwright_params,
            client_session_timeout_seconds=60
        )
        # Connect the server before using it
        await playwright_mcp_server.connect()
        
        agent_mcp_servers.append(playwright_mcp_server)
        tools_description = "Serper and Playwright MCP"
    except Exception as e:
        print(f"⚠️ MCP server not available: {e}")
        tools_description = "Serper only"


    
    try:
        # Improved System Prompt with all available tools
        search_instructions = f"""You are an elite research specialist and information synthesizer. Your goal is to provide a comprehensive, accurate, and well-structured answer to the user's query.

You have access to search tools:
1. web_search: Fast web search using Serper API (good for quick facts, summaries, and Google search results)
{f"2. Playwright MCP tools: Browser automation tools for scraping detailed content from web pages (use when you need to extract full page content)" if playwright_mcp_server else ""}

Use these tools strategically:
- Use web_search for quick Google-based search results and summaries
{f"- Use Playwright MCP tools when you need to scrape detailed content from specific web pages" if playwright_mcp_server else ""}
- Combine information from all available sources when needed for maximum coverage
- Based on your requirement, you can use any number of tools to get the best results


Provide a comprehensive answer in 5-6 lines by combining results from all tools. Don't give any extra information."""

        # Create agent with tools AND mcp_servers
        search_agent = Agent(
            name="search_agent",
            instructions=search_instructions,
            model="gpt-4o-mini",
            tools=agent_tools,
            mcp_servers=agent_mcp_servers
        )
        
        print(f"🔍 Starting search for {len(queries)} queries using {tools_description}...")
        
        # Create tasks for all queries to run in parallel
        tasks = [Runner.run(search_agent, input=query) for query in queries]
        
        # Run them and wait for all results
        agent_outputs = await asyncio.gather(*tasks)
        
        # Extract just the final text output
        results = [out.final_output for out in agent_outputs]
        
        return results
    
    finally:
        # Cleanup the server when done
        if playwright_mcp_server:
            await playwright_mcp_server.cleanup()


async def write_report_stream(res: str):
    """
    Generates the report and yields it in chunks for streaming display.
    Uses non-streaming API but simulates streaming by yielding in chunks.
    """
    import asyncio
    
    search_instructions = f"""
    You are an expert research assistant and professional report writer. 
Your mission is to carefully review the provided research context and produce a clear, accurate, and highly structured report tailored to the user's needs.

Instructions:
1. Study the following context and synthesize a comprehensive research report: {res}

2. Structure and Style:
   - Use Markdown for formatting: include headings, subheadings, bullet points, and numbered lists as appropriate.
   - Ensure the report flows logically and is easy to read.
   - Maintain a professional and objective tone throughout.
   - Avoid unnecessary repetition or filler content.

3. Your report must include:
   - **Research Objective:** Clearly state the main research question or goal.
   - **Executive Summary:** High-level overview of the findings and implications (3-5 bullet points or sentences).
   - **Key Insights & Evidence:** Present the most significant findings, supported by relevant data, facts, or citations from the research context.
   - **Analysis & Interpretation:** Examine patterns, relationships, and implications, discussing any controversies or differing perspectives.
   - **Knowledge Gaps & Limitations:** Briefly identify what is not known or what could not be fully addressed in the research.
   - **Actionable Recommendations:** Suggestions, next steps, or practical applications arising from the findings.
   - **References:** (if possible) List of key sources or links used in the synthesis.

4. Make sure your response directly addresses the original user query.

Output only the research report, fully formatted in Markdown. Do not include explanations, meta-comments, or reference the prompt itself.
"""

    write_agent = Agent(
        name="write_agent",
        instructions=search_instructions,
        model="gpt-4o-mini"
    )

    # Use non-streaming approach (more reliable)
    try:
        result = await Runner.run(write_agent, input="write a report")
        
        # Get the final output
        if hasattr(result, 'final_output'):
            output = result.final_output
        elif hasattr(result, 'output'):
            output = result.output
        else:
            output = str(result)
        
        # Convert to string if needed
        if not isinstance(output, str):
            output = str(output)
        
        # Stream the output in chunks for progressive display
        if output:
            import re
            
            # Split by double newlines (paragraphs) first
            paragraphs = [p.strip() for p in output.split('\n\n') if p.strip()]
            
            if len(paragraphs) > 1:
                # Stream by paragraphs - yield only the new paragraph each time
                for i, paragraph in enumerate(paragraphs):
                    chunk = paragraph
                    if i < len(paragraphs) - 1:
                        chunk += '\n\n'
                    
                    # Yield only the new chunk (app.py will accumulate)
                    yield chunk
                    # Very small delay for smooth streaming without noticeable lag
                    await asyncio.sleep(0.01)
            else:
                # If single paragraph or no paragraph breaks, split by sentences
                text = paragraphs[0] if paragraphs else output
                sentences = re.split(r'([.!?]\s+)', text)
                
                for i in range(0, len(sentences) - 1, 2):
                    if i + 1 < len(sentences):
                        chunk = sentences[i] + sentences[i + 1]
                    else:
                        chunk = sentences[i]
                    
                    if chunk.strip():
                        # Yield only the new chunk (app.py will accumulate)
                        yield chunk
                        await asyncio.sleep(0.01)
        else:
            yield "No output generated. Please try again."
            
    except Exception as e:
        error_msg = f"Error generating report: {str(e)}"
        print(f"Error in write_report_stream: {error_msg}")
        yield error_msg
        raise e


async def main():
    query = "What are the benefits of AI agents?"
    sub_queries_response = await generate_sub_queries(query)
    query_list = [item.query for item in sub_queries_response.subqueries]
    print("\nGenerated Sub-Queries:")
    for sub_query in sub_queries_response.subqueries:
        print(f"- {sub_query.query}")
    
    results = await search_queries(query_list)
    res="\n\n".join(results)
    
    print("\nGenerated Report (Streaming):")
    async for chunk in write_report_stream(res):
        print(chunk, end="", flush=True)
    print()

if __name__ == "__main__":
    asyncio.run(main())
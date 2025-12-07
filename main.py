# Import the Agent framework from openai-agents SDK
import os
import asyncio
from agents import Agent, Runner, function_tool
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
    Uses Serper API for web search.
    """
    # Improved System Prompt - Clear and directive
    search_instructions = """You are a research specialist tasked with answering questions using web search.

IMPORTANT: You MUST follow these steps:
1. Use the web_search tool to search for information about the user's question
2. After getting search results, analyze and synthesize the information
3. Provide a clear, concise answer in 5-6 lines

WORKFLOW:
- First, call web_search with the user's query
- Review the search results carefully
- Extract the most relevant information
- Write a comprehensive 5-6 line answer based on the search results

Always use the web_search tool before answering. Never provide an empty response."""

    # Create agent with web_search tool only
    search_agent = Agent(
        name="search_agent",
        instructions=search_instructions,
        model="gpt-4o-mini",
        tools=[web_search]
    )
    
    print(f"🔍 Starting search for {len(queries)} queries using Serper API...")
    
    # Create tasks for all queries to run in parallel
    tasks = [Runner.run(search_agent, input=query) for query in queries]
    
    # Run them and wait for all results
    agent_outputs = await asyncio.gather(*tasks)
    
    # Extract just the final text output
    results = [out.final_output for out in agent_outputs]
    
    return results


async def write_report_stream(res: str):
    """
    Generates the report and yields it in chunks for streaming display.
    Uses non-streaming API but simulates streaming by yielding in chunks.
    """
    import asyncio
    
    search_instructions = f"""
You are an expert research analyst and professional report writer specializing in deep research and comprehensive analysis.
Your mission is to carefully review the provided research context and produce a thorough, insightful, and well-structured research report with substantial depth and evidence.

Instructions:
1. Study the following context and synthesize a comprehensive research report: {res}

2. Structure and Style:
   - Use Markdown for formatting: include headings, subheadings, bullet points, numbered lists, and tables as appropriate.
   - Ensure the report flows logically and is easy to read.
   - Maintain a professional, analytical, and authoritative tone throughout.
   - Support all claims with evidence, data, and citations from the research.
   - Prioritize depth and comprehensiveness over brevity.
   - Avoid unnecessary repetition or filler content.

3. Your report MUST include these sections in order:

   - **Research Objective:** Clearly state the main research question or goal being investigated.
   
   - **Executive Summary:** 
     * High-level overview of the key findings and their significance
     * 4-6 bullet points covering the most critical insights
     * Highlight any surprising or notable discoveries
   
   - **Key Findings & Evidence:** 
     * Present the most significant research findings with supporting data
     * Include statistics, facts, expert opinions, and citations
     * Organize findings thematically or by importance
     * Use subheadings to break down complex topics
   
   - **Detailed Examples & Case Studies:**
     * Provide 2-4 real-world examples that illustrate the findings
     * Include specific data points, numbers, dates, and concrete details
     * Show different scenarios, use cases, or applications
     * Cite sources for each example when available
   
   - **In-Depth Analysis & Interpretation:** 
     * Examine patterns, trends, and relationships in the data
     * Discuss implications and broader significance
     * Compare different perspectives, approaches, or methodologies
     * Address controversies, debates, or conflicting evidence
     * Identify cause-and-effect relationships
   
   - **Challenges & Limitations:** 
     * Identify gaps in the current research or available data
     * Note methodological limitations or uncertainties
     * Acknowledge what could not be fully addressed
     * Discuss areas of ongoing debate or investigation

   
   - **Sources & References:** 
     * List all key sources cited in the report (with URLs when available)
     * Organize by relevance or category if helpful
     * Include publication dates and author credentials when known

4. Depth and Quality Standards:
   - Aim for comprehensive coverage of the topic
   - Include quantitative data and specific metrics wherever possible
   - Cite specific sources, studies, or expert opinions
   - Provide context and background for complex topics
   - Make the report substantive enough to serve as a definitive resource on the topic

5. Make sure your response directly addresses the original research query with thorough, well-researched insights.

Output only the research report, fully formatted in Markdown. Do not include meta-comments or reference this prompt.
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
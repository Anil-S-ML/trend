import subprocess
import streamlit as st
import os
import tempfile
import gc
import base64
import time
import yaml

from tqdm import tqdm
from brightdata_scrapper import *
from dotenv import load_dotenv
load_dotenv()

# Disable CrewAI telemetry to avoid signal handler errors in Streamlit
os.environ["OTEL_SDK_DISABLED"] = "true"

from crewai import Agent, Crew, Process, Task, LLM
from crewai_tools import FileReadTool

docs_tool = FileReadTool()

bright_data_api_key = os.getenv("BRIGHT_DATA_API_KEY")

@st.cache_resource
def load_llm():
    openai_api_key = os.getenv("OPENAI_API_KEY")

    # Check if OpenAI API key is set and valid
    if openai_api_key and openai_api_key != "your-openai-api-key-here":
        llm = LLM(
            model="gpt-4o",
            api_key=openai_api_key,
            timeout=300  # 5 minutes timeout
        )
    else:
        # Fallback to Ollama (local LLM)
        st.info("ℹ️ Using Ollama (llama3.2:3b) - Local LLM. Transcripts will be truncated to 300 lines each for performance.")
        llm = LLM(
            model="ollama/llama3.2:3b",
            base_url="http://localhost:11434",
            timeout=300  # 5 minutes timeout (reduced from default 10 minutes)
        )
    return llm

# ===========================
#   Define Agents & Tasks
# ===========================
def create_agents_and_tasks():
    """Creates a Crew for analysis of the channel scrapped output"""

    with open("config.yaml", 'r') as file:
        config = yaml.safe_load(file)
    
    analysis_agent = Agent(
        role=config["agents"][0]["role"],
        goal=config["agents"][0]["goal"],
        backstory=config["agents"][0]["backstory"],
        verbose=True,
        llm=load_llm()
    )

    response_synthesizer_agent = Agent(
        role=config["agents"][1]["role"],
        goal=config["agents"][1]["goal"],
        backstory=config["agents"][1]["backstory"],
        verbose=True,
        llm=load_llm()
    )

    analysis_task = Task(
        description=config["tasks"][0]["description"],
        expected_output=config["tasks"][0]["expected_output"],
        agent=analysis_agent
    )

    response_task = Task(
        description=config["tasks"][1]["description"],
        expected_output=config["tasks"][1]["expected_output"],
        agent=response_synthesizer_agent
    )

    crew = Crew(
        agents=[analysis_agent, response_synthesizer_agent],
        tasks=[analysis_task, response_task],
        process=Process.sequential,
        verbose=True
    )
    return crew

# ===========================
#   Streamlit Setup
# ===========================

st.markdown("""
    # YouTube Trend Analysis powered by <img src="data:image/png;base64,{}" width="120" style="vertical-align: -3px;"> & <img src="data:image/png;base64,{}" width="120" style="vertical-align: -3px;">
""".format(base64.b64encode(open("assets/crewai.png", "rb").read()).decode(), base64.b64encode(open("assets/brightdata.png", "rb").read()).decode()), unsafe_allow_html=True)


if "messages" not in st.session_state:
    st.session_state.messages = []  # Chat history

if "response" not in st.session_state:
    st.session_state.response = None

if "crew" not in st.session_state:
    st.session_state.crew = None      # Store the Crew object

def reset_chat():
    st.session_state.messages = []
    gc.collect()

def start_analysis():
    # Create a status container
    
    
    with st.spinner('Scraping videos... This may take a moment.'):

        status_container = st.empty()
        status_container.info("Extracting videos from the channels...")
        channel_snapshot_id = trigger_scraping_channels(bright_data_api_key, st.session_state.youtube_channels, 10, st.session_state.start_date, st.session_state.end_date, "Latest", "")
        status = get_progress(bright_data_api_key, channel_snapshot_id['snapshot_id'])

        while status['status'] != "ready":
            status_container.info(f"Current status: {status['status']}")
            time.sleep(10)
            status = get_progress(bright_data_api_key, channel_snapshot_id['snapshot_id'])

            if status['status'] == "failed":
                status_container.error(f"Scraping failed: {status}")
                return
        
        if status['status'] == "ready":
            status_container.success("Scraping completed successfully!")

            # Show a list of YouTube vidoes here in a scrollable container

            channel_scrapped_output = get_output(bright_data_api_key, status['snapshot_id'], format="json")

            # Check if we got valid output
            if not channel_scrapped_output or len(channel_scrapped_output) == 0:
                status_container.error("No data returned from the API. Please check your API key and try again.")
                return

            # Filter out videos with errors
            valid_videos = [video for video in channel_scrapped_output if 'error' not in video]
            error_videos = [video for video in channel_scrapped_output if 'error' in video]

            # Show error summary if there are any errors
            if error_videos:
                error_messages = {}
                for video in error_videos:
                    error_msg = video.get('error', 'Unknown error')
                    error_messages[error_msg] = error_messages.get(error_msg, 0) + 1

                st.warning(f"⚠️ {len(error_videos)} video(s) had errors:")
                for error_msg, count in error_messages.items():
                    st.write(f"  - {error_msg}: {count} video(s)")

            # Check if we have any valid videos
            if len(valid_videos) == 0:
                status_container.error("❌ No valid videos found. All videos had errors. Please try a different date range or channel.")
                return

            # Use valid videos for processing
            channel_scrapped_output = valid_videos
            st.success(f"✅ Found {len(valid_videos)} valid video(s) to analyze!")

            st.markdown("## YouTube Videos Extracted")
            # Create a container for the carousel
            carousel_container = st.container()

            # Calculate number of videos per row (adjust as needed)
            videos_per_row = 3

            with carousel_container:
                # Calculate number of rows needed
                num_videos = len(channel_scrapped_output)
                num_rows = (num_videos + videos_per_row - 1) // videos_per_row

                for row in range(num_rows):
                    # Create columns for each row
                    cols = st.columns(videos_per_row)

                    # Fill each column with a video
                    for col_idx in range(videos_per_row):
                        video_idx = row * videos_per_row + col_idx

                        # Check if we still have videos to display
                        if video_idx < num_videos:
                            video_data = channel_scrapped_output[video_idx]
                            with cols[col_idx]:
                                # Try to get URL from input field if url field doesn't exist
                                video_url = video_data.get('url') or video_data.get('input', {}).get('url')
                                if video_url:
                                    st.video(video_url)
                                    # Show video title if available
                                    if 'title' in video_data:
                                        st.caption(video_data['title'])
                                else:
                                    st.warning(f"No URL found for video {video_idx + 1}")

            status_container.info("Processing transcripts...")
            st.session_state.all_files = []

            # Create transcripts directory if it doesn't exist
            os.makedirs("transcripts", exist_ok=True)

            # Calculate transcripts
            for i in tqdm(range(len(channel_scrapped_output))):
                video_data = channel_scrapped_output[i]

                # Check if required fields exist
                if 'shortcode' not in video_data:
                    print(f"Skipping video {i}: missing shortcode")
                    continue

                if 'formatted_transcript' not in video_data or not video_data['formatted_transcript']:
                    print(f"Skipping video {i}: missing or empty transcript")
                    continue

                # save transcript to file
                youtube_video_id = video_data['shortcode']

                file = "transcripts/" + youtube_video_id + ".txt"
                st.session_state.all_files.append(file)

                with open(file, "w") as f:
                    for transcript_entry in video_data['formatted_transcript']:
                        text = transcript_entry.get('text', '')
                        start_time = transcript_entry.get('start_time', 0)
                        end_time = transcript_entry.get('end_time', 0)
                        f.write(f"({start_time:.2f}-{end_time:.2f}): {text}\n")

            st.session_state.channel_scrapped_output = channel_scrapped_output

            if len(st.session_state.all_files) == 0:
                status_container.warning("No transcripts were found in the scraped videos.")
                return

            status_container.success("Scraping complete! We shall now analyze the videos and report trends...")

        else:
            status_container.error(f"Scraping failed with status: {status}")

    if status['status'] == "ready":

        status_container = st.empty()
        with st.spinner('The agent is analyzing the videos... This may take a moment.'):
            # Read all transcript files and combine their content
            # Limit lines per transcript to avoid overwhelming small LLMs
            MAX_LINES_PER_TRANSCRIPT = 300
            transcript_contents = []
            truncated_count = 0

            for file_path in st.session_state.all_files:
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        lines = f.readlines()

                        # Truncate if too long
                        if len(lines) > MAX_LINES_PER_TRANSCRIPT:
                            truncated_count += 1
                            lines = lines[:MAX_LINES_PER_TRANSCRIPT]
                            content = ''.join(lines) + f"\n\n[... Transcript truncated after {MAX_LINES_PER_TRANSCRIPT} lines for performance ...]"
                        else:
                            content = ''.join(lines)

                        transcript_contents.append(f"=== Transcript from {file_path} ===\n{content}\n")
                except Exception as e:
                    st.error(f"Error reading {file_path}: {e}")

            # Show warning if transcripts were truncated
            if truncated_count > 0:
                st.warning(f"⚠️ {truncated_count} transcript(s) were truncated to {MAX_LINES_PER_TRANSCRIPT} lines each to work with the small LLM model (llama3.2:3b). For full analysis, consider using a larger model like llama3.1:8b or GPT-4.")

            # Combine all transcripts into one string
            all_transcripts = "\n\n".join(transcript_contents)

            # create crew
            st.session_state.crew = create_agents_and_tasks()
            st.session_state.response = st.session_state.crew.kickoff(inputs={
                "file_paths": ", ".join(st.session_state.all_files),
                "transcript_content": all_transcripts
            })
                    


# ===========================
#   Sidebar
# ===========================
with st.sidebar:
    st.header("YouTube Channels")
    
    # Initialize the channels list in session state if it doesn't exist
    if "youtube_channels" not in st.session_state:
        st.session_state.youtube_channels = [""]  # Start with one empty field
    
    # Function to add new channel field
    def add_channel_field():
        st.session_state.youtube_channels.append("")
    
    # Create input fields for each channel
    for i, channel in enumerate(st.session_state.youtube_channels):
        col1, col2 = st.columns([6, 1])
        with col1:
            st.session_state.youtube_channels[i] = st.text_input(
                "Channel URL",
                value=channel,
                key=f"channel_{i}",
                label_visibility="collapsed"
            )
        # Show remove button for all except the first field
        with col2:
            if i > 0:
                if st.button("❌", key=f"remove_{i}"):
                    st.session_state.youtube_channels.pop(i)
                    st.rerun()
    
    # Add channel button
    st.button("Add Channel ➕", on_click=add_channel_field)
    
    st.divider()
    
    st.subheader("Date Range")
    col1, col2 = st.columns(2)
    with col1:
        start_date = st.date_input("Start Date")
        st.session_state.start_date = start_date
        # store date as string
        st.session_state.start_date = start_date.strftime("%Y-%m-%d")
    with col2:
        end_date = st.date_input("End Date")
        st.session_state.end_date = end_date
        st.session_state.end_date = end_date.strftime("%Y-%m-%d")

    st.divider()
    st.button("Start Analysis 🚀", type="primary", on_click=start_analysis)
    # st.button("Clear Chat", on_click=reset_chat)

# ===========================
#   Main Chat Interface
# ===========================

# Main content area
if st.session_state.response:
    with st.spinner('Generating content... This may take a moment.'):
        try:
            result = st.session_state.response
            st.markdown("### Generated Analysis")
            st.markdown(result)
            
            # Add download button
            st.download_button(
                label="Download Content",
                data=result.raw,
                file_name=f"youtube_trend_analysis.md",
                mime="text/markdown"
            )
        except Exception as e:
            st.error(f"An error occurred: {str(e)}")

# Footer
st.markdown("---")
st.markdown("Built with CrewAI, Bright Data and Streamlit")

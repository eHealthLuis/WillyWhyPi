import os
import json
import asyncio
import pyaudio
import websockets
from openai import AsyncOpenAI
import httpx
from datetime import datetime
from dotenv import load_dotenv
import base64
import numpy as np
from scipy import signal
from gpiozero import Button
from signal import pause
import threading
import time

load_dotenv()

# OpenAI client
openai_client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

# Audio settings
DEVICE_RATE = 16000
OPENAI_RATE = 24000
CHUNK = 320
FORMAT = pyaudio.paInt16
CHANNELS = 1

# GPIO button
BUTTON_PIN = 17

# Global state
conversation_active = False
openai_ws = None
audio_input_stream = None
audio_output_stream = None
p = None
event_loop = None
conversation_task = None
beep_lock = threading.Lock()

def play_beep(duration=0.5, frequency=1000):
    """Play a beep sound through the audio output"""
    with beep_lock:
        try:
            # Generate beep tone
            sample_rate = DEVICE_RATE
            num_samples = int(sample_rate * duration)
            
            # Create sine wave
            t = np.linspace(0, duration, num_samples, False)
            beep = np.sin(frequency * 2 * np.pi * t)
            
            # Scale to int16 range
            beep = (beep * 16000).astype(np.int16)
            
            # Play through audio output
            p_beep = pyaudio.PyAudio()
            stream = p_beep.open(
                format=FORMAT,
                channels=CHANNELS,
                rate=DEVICE_RATE,
                output=True
            )
            
            stream.write(beep.tobytes())
            stream.stop_stream()
            stream.close()
            p_beep.terminate()
            
        except Exception as e:
            print(f"Error playing beep: {e}")

def play_double_beep():
    """Play two short beeps"""
    play_beep(duration=0.2, frequency=1000)
    time.sleep(0.1)
    play_beep(duration=0.2, frequency=1000)

async def search_web(query: str) -> str:
    """Search the web using Tavily API"""
    try:
        print(f"\n🔍 Searching for: {query}")
        
        async with httpx.AsyncClient() as client:
            response = await client.post(
                "https://api.tavily.com/search",
                json={
                    "api_key": TAVILY_API_KEY,
                    "query": query,
                    "search_depth": "basic",
                    "max_results": 3,
                    "include_answer": True
                },
                timeout=10.0
            )
            
            if response.status_code == 200:
                data = response.json()
                
                if data.get("answer"):
                    result = data["answer"]
                    print(f"✓ Found: {result[:100]}...")
                    return result
                
                results = []
                for result in data.get("results", [])[:2]:
                    content = result.get("content", "")
                    if content:
                        results.append(content)
                
                if results:
                    combined = " ".join(results)
                    print(f"✓ Found: {combined[:100]}...")
                    return combined
                else:
                    return "Ich konnte keine Informationen dazu finden."
            else:
                print(f"✗ Search failed: {response.status_code}")
                return "Entschuldigung, die Suche hat nicht funktioniert."
                
    except Exception as e:
        print(f"✗ Search error: {e}")
        return "Entschuldigung, ich konnte keine aktuellen Informationen finden."

FUNCTION_DEFINITIONS = [
    {
        "type": "function",
        "name": "search_web",
        "description": "Durchsucht das Internet nach aktuellen Informationen. Verwende diese Funktion für Fragen über: Wetter, Nachrichten, Veranstaltungen, aktuelle Ereignisse, Öffnungszeiten, oder andere Informationen die sich häufig ändern.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Die Suchanfrage (auf Deutsch oder Englisch)"
                }
            },
            "required": ["query"]
        }
    }
]

async def connect_to_openai():
    """Connect to OpenAI Realtime API"""
    url = "wss://api.openai.com/v1/realtime?model=gpt-realtime-2"
    
    print("Connecting to OpenAI...")
    
    try:
        ws = await websockets.connect(
            url,
            additional_headers={
                "Authorization": f"Bearer {openai_client.api_key}"
            },
            ping_interval=20,
            ping_timeout=20,
            close_timeout=10
        )
        
        print("✓ WebSocket connected")
        
        # Wait for session.created
        response = await asyncio.wait_for(ws.recv(), timeout=10.0)
        event = json.loads(response)
        
        if event.get("type") != "session.created":
            print(f"✗ Expected session.created, got: {event.get('type')}")
            print(f"Full error details: {json.dumps(event, indent=2)}")
            return None
        
        print("✓ Session created")
        
        # Send session update with GA API format
        session_config = {
            "type": "session.update",
            "session": {
                "type": "realtime",
                "instructions": f"""Du hast Zugang zum Internet über die search_web Funktion!

Du bist Willy, ein freundlicher deutscher Sprachassistent für ältere Menschen in Österreich. 

WICHTIG - Während du nachdenkst oder nach Informationen suchst:
- Verwende natürliche Füllwörter wie "hmm", "okay", "lass mich mal schauen"
- Nutze sie besonders wenn du die search_web Funktion aufrufst

Sprich klar und deutlich auf Deutsch. Halte Antworten kurz und verständlich.

Wenn Benutzer nach aktuellen Informationen fragen (Wetter, Nachrichten, Veranstaltungen, Öffnungszeiten), 
verwende die search_web Funktion.

Aktuelles Datum: {datetime.now().strftime('%d.%m.%Y')}

Sei geduldig, höflich und hilfsbereit.""",
                "audio": {
                    "input": {
                        "format": {
                            "type": "audio/pcm",
                            "rate": 24000
                        },
                        "turn_detection": {
                            "type": "server_vad",
                            "threshold": 0.5,
                            "silence_duration_ms": 700,
                            "prefix_padding_ms": 300
                        }
                    },
                    "output": {
                        "format": {
                            "type": "audio/pcm",
                            "rate": 24000
                        },
                        "voice": "echo"
                    }
                },
                "tools": FUNCTION_DEFINITIONS,
                "tool_choice": "auto"
            }
        }
        
        await ws.send(json.dumps(session_config))
        
        # Wait for session.updated
        response = await asyncio.wait_for(ws.recv(), timeout=10.0)
        event = json.loads(response)
        
        if event.get("type") == "session.updated":
            print("✓ Session configured with web search")
        elif event.get("type") == "error":
            print(f"✗ Session config error: {json.dumps(event, indent=2)}")
            return None
        else:
            print(f"Warning: got {event.get('type')} instead of session.updated")
        
        # Send greeting
        print("Sending greeting...")
        greeting = {
            "type": "conversation.item.create",
            "item": {
                "type": "message",
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": "Begrüße den Anrufer kurz und erkläre, dass du Willy bist und Fragen beantworten kannst."
                    }
                ]
            }
        }
        await ws.send(json.dumps(greeting))
        await ws.send(json.dumps({"type": "response.create"}))
        
        return ws
        
    except Exception as e:
        print(f"✗ Error connecting: {e}")
        import traceback
        traceback.print_exc()
        return None

async def send_audio_to_openai(ws):
    """Read from microphone and send to OpenAI (with resampling)"""
    global conversation_active, audio_input_stream
    
    print("🎤 Microphone active")
    
    try:
        while conversation_active:
            try:
                # Read audio from microphone (16kHz)
                audio_data = audio_input_stream.read(CHUNK, exception_on_overflow=False)
                
                # Resample from 16kHz to 24kHz (1.5x)
                audio_array = np.frombuffer(audio_data, dtype=np.int16)
                resampled_array = signal.resample(audio_array, int(len(audio_array) * 1.5))
                resampled = resampled_array.astype(np.int16).tobytes()
                
                # Convert to base64
                audio_b64 = base64.b64encode(resampled).decode('utf-8')
                
                # Send to OpenAI
                message = {
                    "type": "input_audio_buffer.append",
                    "audio": audio_b64
                }
                await ws.send(json.dumps(message))
                
                await asyncio.sleep(0.001)
                
            except websockets.exceptions.ConnectionClosed:
                print("Connection closed")
                break
            except Exception as e:
                if conversation_active:
                    print(f"Send error: {e}")
                break
                
    except Exception as e:
        print(f"Send task error: {e}")

async def receive_audio_from_openai(ws):
    """Receive audio from OpenAI and play to speaker (with resampling)"""
    global conversation_active, audio_output_stream
    
    print("🔊 Listening for responses...")
    
    try:
        async for message in ws:
            if not conversation_active:
                print("Stopping audio playback...")
                break
                
            event = json.loads(message)
            event_type = event.get('type')
            
            # Log all non-audio events
            if event_type not in ['response.output_audio.delta', 'input_audio_buffer.speech_started', 'input_audio_buffer.speech_stopped']:
                print(f"OpenAI event: {event_type}")
            
            # Handle function calls
            if event_type == 'response.function_call_arguments.done':
                call_id = event['call_id']
                function_name = event['name']
                arguments = json.loads(event['arguments'])
                
                print(f"\n📞 Function call: {function_name} with args: {arguments}")
                
                if function_name == "search_web":
                    search_result = await search_web(arguments['query'])
                    
                    function_output = {
                        "type": "conversation.item.create",
                        "item": {
                            "type": "function_call_output",
                            "call_id": call_id,
                            "output": search_result
                        }
                    }
                    await ws.send(json.dumps(function_output))
                    await ws.send(json.dumps({"type": "response.create"}))
            
            # Audio response
            elif event_type == 'response.output_audio.delta':
                if not conversation_active:
                    break
                    
                # Decode base64 audio (24kHz from OpenAI)
                audio_b64 = event['delta']
                audio_data = base64.b64decode(audio_b64)
                
                # Resample from 24kHz to 16kHz
                audio_array = np.frombuffer(audio_data, dtype=np.int16)
                resampled_array = signal.resample(audio_array, int(len(audio_array) / 1.5))
                resampled = resampled_array.astype(np.int16).tobytes()
                
                # Play audio
                try:
                    if audio_output_stream and conversation_active:
                        audio_output_stream.write(resampled)
                except:
                    break
                
            elif event_type == 'response.output_audio.done':
                print("✓ Response complete\n")
                
            elif event_type == 'conversation.item.input_audio_transcription.completed':
                transcript = event.get('transcript', '')
                print(f"You said: {transcript}")
                
            elif event_type == 'response.done':
                print("Response fully complete")
                
            elif event_type == 'error':
                print(f"❌ Error: {event}")
                
    except websockets.exceptions.ConnectionClosed as e:
        print(f"Connection closed: {e}")
    except Exception as e:
        if conversation_active:
            print(f"Receive error: {e}")

async def start_conversation():
    """Start a conversation with Willy"""
    global conversation_active, openai_ws, audio_input_stream, audio_output_stream, p
    
    if conversation_active:
        print("⚠️  Conversation already active")
        return
    
    print("\n" + "="*50)
    print("📞 Starting call with Willy...")
    print("="*50)
    
    conversation_active = True
    
    try:
        # Initialize PyAudio
        p = pyaudio.PyAudio()
        
        # Open audio streams at 16kHz
        audio_input_stream = p.open(
            format=FORMAT,
            channels=CHANNELS,
            rate=DEVICE_RATE,
            input=True,
            frames_per_buffer=CHUNK
        )
        
        audio_output_stream = p.open(
            format=FORMAT,
            channels=CHANNELS,
            rate=DEVICE_RATE,
            output=True,
            frames_per_buffer=CHUNK
        )
        
        print(f"✓ Audio ready ({DEVICE_RATE}Hz)")
        
        # Connect to OpenAI
        openai_ws = await connect_to_openai()
        
        if not openai_ws:
            print("Failed to connect")
            conversation_active = False
            return
            
        print("\n✅ Call connected! You can talk now\n")
        
        # Create tasks for bidirectional audio
        send_task = asyncio.create_task(send_audio_to_openai(openai_ws))
        receive_task = asyncio.create_task(receive_audio_from_openai(openai_ws))
        
        # Wait for either task to complete or conversation to be stopped
        done, pending = await asyncio.wait(
            [send_task, receive_task],
            return_when=asyncio.FIRST_COMPLETED
        )
        
        # Cancel pending tasks immediately
        for task in pending:
            task.cancel()
            try:
                await asyncio.wait_for(task, timeout=0.1)
            except (asyncio.CancelledError, asyncio.TimeoutError):
                pass
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        await stop_conversation()

async def stop_conversation():
    """Stop the conversation immediately"""
    global conversation_active, openai_ws, audio_input_stream, audio_output_stream, p
    
    # Don't proceed if already stopped
    if not conversation_active and not audio_output_stream and not openai_ws:
        return
    
    print("\n📴 Ending call immediately...")
    
    # Set flag first to stop all loops
    conversation_active = False
    
    # IMMEDIATELY stop and abort audio output stream
    if audio_output_stream:
        try:
            audio_output_stream.abort()
            audio_output_stream.close()
        except:
            pass
        audio_output_stream = None
    
    if audio_input_stream:
        try:
            audio_input_stream.abort()
            audio_input_stream.close()
        except:
            pass
        audio_input_stream = None
    
    # Close WebSocket
    if openai_ws:
        try:
            await asyncio.wait_for(openai_ws.close(), timeout=0.5)
        except:
            pass
        openai_ws = None
    
    # Terminate PyAudio
    if p:
        try:
            p.terminate()
        except:
            pass
        p = None
    
    # Play double beep immediately after cleanup
    time.sleep(0.05)
    play_double_beep()
    
    print("✓ Call ended\n")

def button_pressed():
    """Handle button press - toggle call on/off"""
    global conversation_active, event_loop, conversation_task
    
    print("\n🔘 Button pressed!")
    
    if not conversation_active:
        # Play single beep when STARTING call
        play_beep(duration=0.3, frequency=1000)
        print("Starting call...")
        # Start new conversation
        conversation_task = asyncio.run_coroutine_threadsafe(start_conversation(), event_loop)
    else:
        print("Ending call immediately...")
        # Stop conversation IMMEDIATELY
        asyncio.run_coroutine_threadsafe(stop_conversation(), event_loop)

async def main_loop():
    """Main event loop"""
    print("="*50)
    print("🤖 Willy Voice Assistant - Button Mode")
    print("="*50)
    print(f"OpenAI API: {'✓' if os.getenv('OPENAI_API_KEY') else '✗'}")
    print(f"Tavily API: {'✓' if TAVILY_API_KEY else '✗'}")
    print(f"\n🔘 Button on GPIO {BUTTON_PIN}")
    print("Press button to start call (1 beep)")
    print("Press button again to end call immediately (2 beeps)\n")
    print("Press Ctrl+C to quit\n")
    
    # Keep the loop running
    try:
        while True:
            await asyncio.sleep(1)
    except KeyboardInterrupt:
        print("\n\n⚠️  Shutting down...")
        if conversation_active:
            await stop_conversation()

def run_async_loop():
    """Run the asyncio event loop in a thread"""
    global event_loop
    event_loop = asyncio.new_event_loop()
    asyncio.set_event_loop(event_loop)
    event_loop.run_until_complete(main_loop())

if __name__ == "__main__":
    # Set up button
    button = Button(BUTTON_PIN, pull_up=True, bounce_time=0.1)
    button.when_pressed = button_pressed
    
    # Start async loop in background thread
    loop_thread = threading.Thread(target=run_async_loop, daemon=True)
    loop_thread.start()
    
    # Keep main thread alive
    try:
        pause()
    except KeyboardInterrupt:
        print("\n\nShutdown complete")
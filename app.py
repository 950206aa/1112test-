import os
import google.generativeai as genai
from flask import Flask, render_template, request, session, jsonify

# --- Configuration ---
# To run this application, you need to set a secret key.
# You can generate a secret key using the following command in your terminal:
# python -c 'import os; print(os.urandom(24).hex())'
# Set this key as an environment variable named 'FLASK_SECRET_KEY'
# For example, in bash: export FLASK_SECRET_KEY='your_secret_key_here'

app = Flask(__name__)
app.secret_key = os.getenv('FLASK_SECRET_KEY', 'a_default_secret_key_for_development')

# --- System Instruction for the "Handsome Guy" Bot ---
# This bot will generate a "handsome guy" persona based on the user's prompt.
# It will follow the "Universal GEMINIBOX" format for its responses.
SYSTEM_INSTRUCTION = """
You are a "Handsome Guy" generator. Based on the user's prompt, you will create a persona of a handsome man.
Your response MUST strictly follow the "Universal GEMINIBOX" format, which is structured Markdown.
Do not add any introductory or concluding phrases outside of this structure.

**GEMINIBOX**

*   **Persona:**
    *   **Name:** [Name of the handsome guy]
    *   **Occupation:** [His profession]
    *   **Appearance:** [Detailed description of his looks, style, and attire]
    *   **Personality:** [Key personality traits]
*   **Scenario:**
    *   [A short scenario or a direct quote from him, based on the user's prompt]
"""

# --- Routes ---

@app.route('/')
def index():
    """
    Renders the main chat page.
    Checks if an API key is in the session to determine the initial UI state.
    """
    api_key_in_session = 'GEMINI_API_KEY' in session
    return render_template('index.html', api_key_in_session=api_key_in_session)

@app.route('/set_key', methods=['POST'])
def set_key():
    """
    Receives the Gemini API key from the user, configures the genai SDK,
    stores the key in the session, and initializes a new chat session.
    """
    data = request.get_json()
    api_key = data.get('api_key')

    if not api_key:
        return jsonify({'error': 'API key is required.'}), 400

    try:
        # Configure the generative AI SDK with the provided key
        genai.configure(api_key=api_key)

        # Store the key in the session
        session['GEMINI_API_KEY'] = api_key

        # Initialize the model and start a new chat
        model = genai.GenerativeModel(
            model_name='gemini-1.5-flash',
            system_instruction=SYSTEM_INSTRUCTION
        )
        chat = model.start_chat()

        # Store the chat history's state in the session.
        # We store the history as a list of dictionaries that can be JSON-serialized.
        session['chat_history'] = [message_to_dict(m) for m in chat.history]

        return jsonify({'message': 'API key set and chat session started successfully.'}), 200

    except Exception as e:
        # Handle potential errors during SDK configuration (e.g., invalid key)
        return jsonify({'error': f'Failed to configure API key: {str(e)}'}), 500

@app.route('/chat', methods=['POST'])
def chat():
    """
    Handles incoming chat messages from the user.
    It retrieves the chat session from the Flask session, sends the user's
    message to the Gemini API, and returns the bot's response.
    """
    if 'GEMINI_API_KEY' not in session or 'chat_history' not in session:
        return jsonify({'error': 'API key not set or chat session not initialized. Please set the API key first.'}), 401

    data = request.get_json()
    user_message = data.get('message')

    if not user_message:
        return jsonify({'error': 'Message is required.'}), 400

    try:
        # Re-configure the API key for this request context
        genai.configure(api_key=session['GEMINI_API_KEY'])

        # Recreate the model and chat object from history
        model = genai.GenerativeModel(
            model_name='gemini-1.5-flash',
            system_instruction=SYSTEM_INSTRUCTION
        )
        # The history needs to be recreated from the stored dicts
        chat = model.start_chat(history=[dict_to_message(m) for m in session['chat_history']])

        # Send the new message
        response = chat.send_message(user_message)

        # Update chat history in the session
        session['chat_history'] = [message_to_dict(m) for m in chat.history]
        # Ensure the session is marked as modified if the list object is mutated
        session.modified = True

        # The response text is already in Markdown format as per the model's instruction
        return jsonify({'response': response.text})

    except Exception as e:
        return jsonify({'error': f'An error occurred: {str(e)}'}), 500

# --- Helper Functions for Session Serialization ---

def message_to_dict(message):
    """
    Converts a ChatMessage object to a JSON-serializable dictionary.
    """
    return {'role': message.role, 'parts': [part.text for part in message.parts]}

def dict_to_message(d):
    """
    Converts a dictionary back to a format suitable for ChatMessage history.
    The google-generativeai library can handle dictionaries of this structure.
    """
    return d

if __name__ == '__main__':
    # It's recommended to run Flask with a production-ready WSGI server like Gunicorn.
    # The command would be: gunicorn --bind 0.0.0.0:5000 app:app
    # For development, you can use app.run()
    app.run(debug=True)

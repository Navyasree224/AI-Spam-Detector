from flask import Flask, render_template, request
import sqlite3
import pickle

app = Flask(__name__)

# =========================
# LOAD ML MODEL
# =========================

model = pickle.load(open('model.pkl', 'rb'))
cv = pickle.load(open('vectorizer.pkl', 'rb'))

# =========================
# DASHBOARD COUNTERS
# =========================

total_messages = 0
spam_messages = 0
ham_messages = 0

# =========================
# DATABASE SETUP
# =========================

conn = sqlite3.connect('users.db')

cursor = conn.cursor()

# USERS TABLE

cursor.execute('''

CREATE TABLE IF NOT EXISTS users (

    id INTEGER PRIMARY KEY AUTOINCREMENT,

    username TEXT UNIQUE,

    password TEXT,

    role TEXT

)

''')

# HISTORY TABLE

cursor.execute('''

CREATE TABLE IF NOT EXISTS history (

    id INTEGER PRIMARY KEY AUTOINCREMENT,

    message TEXT,

    result TEXT

)

''')

conn.commit()

# =========================
# CREATE DEFAULT ADMIN
# =========================

cursor.execute(

    "SELECT * FROM users WHERE username=?",

    ("admin",)

)

admin_exists = cursor.fetchone()

if not admin_exists:

    cursor.execute(

        """

        INSERT INTO users

        (username, password, role)

        VALUES (?, ?, ?)

        """,

        (

            "admin",

            "admin123",

            "admin"

        )

    )

    conn.commit()

conn.close()

# =========================
# HOME PAGE
# =========================

@app.route('/')
@app.route('/home')

def home():

    return render_template(

        'index.html',

        username="Guest"

    )

# =========================
# ADMIN DASHBOARD
# =========================

@app.route('/admin')
@app.route('/dashboard')

def admin():

    global total_messages
    global spam_messages
    global ham_messages

    # CONNECT DATABASE

    conn = sqlite3.connect('users.db')

    cursor = conn.cursor()

    # FETCH HISTORY

    cursor.execute(

        """

        SELECT message, result

        FROM history

        ORDER BY id DESC

        """

    )

    history_data = cursor.fetchall()

    conn.close()

    # RENDER DASHBOARD

    return render_template(

        'dashboard.html',

        total=total_messages,

        spam=spam_messages,

        ham=ham_messages,

        history=history_data,

        username="Admin"

    )

# =========================
# SPAM PREDICTION
# =========================

@app.route('/predict', methods=['POST'])

def predict():

    global total_messages
    global spam_messages
    global ham_messages

    message = request.form['message']

    data = cv.transform([message]).toarray()

    prediction = model.predict(data)[0]

    probability = model.predict_proba(data)[0]

    spam_prob = round(probability[1] * 100, 2)

    total_messages += 1

    # =========================
    # RESULT
    # =========================

    if prediction == 1:

        result = f"Spam Message ({spam_prob}%)"

        spam_messages += 1

        confidence = spam_prob

    else:

        safe_prob = round(100 - spam_prob, 2)

        result = f"Not Spam ({safe_prob}%)"

        ham_messages += 1

        confidence = safe_prob

    # =========================
    # SAVE HISTORY TO DATABASE
    # =========================

    conn = sqlite3.connect('users.db')

    cursor = conn.cursor()

    cursor.execute(

        """

        INSERT INTO history

        (message, result)

        VALUES (?, ?)

        """,

        (

            message,

            result

        )

    )

    conn.commit()

    conn.close()

    # =========================
    # RETURN RESULT
    # =========================

    return render_template(

        'index.html',

        prediction=result,

        confidence=confidence,

        username="Guest"

    )

# =========================
# MAIN
# =========================

if __name__ == '__main__':

    app.run(debug=True)
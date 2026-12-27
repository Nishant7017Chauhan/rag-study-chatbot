# Supabase PostgreSQL and pgvector setup

Use these steps to create the database for the chatbot.

1. In Supabase, create a new project.
2. Save the database password in a password manager. You will need it later.
3. Open **Database > Extensions** and enable the `vector` extension.
4. Open **Project Settings > Database** and copy the pooler connection string.
5. Keep the connection string private. Never paste it into chat, git, logs, screenshots, or any other shared place.
6. Open the Supabase SQL Editor.
7. Open `ChatBot/migrations/postgres/001_init.sql`, copy its contents, paste them into the SQL Editor, and run the query.
8. Open **Table Editor** and check every table: `users`, `email_verification_tokens`, `documents`, `chat_sessions`, and `chunks`. RLS must show as enabled for every table.
9. Open `ChatBot/.env` on your computer and add these two lines:

   ```env
   DATABASE_URL=<your pooler connection string>
   EMBEDDING_DIMENSIONS=768
   ```

10. Replace `<your pooler connection string>` only inside your local `.env`. Do not share it or commit it.

The SQL file fixes the embedding dimension at 768. If you change the dimension later, you must re-embed every chunk and rebuild the vector data.

require("dotenv").config();
const express = require("express");
const multer = require("multer");
const fs = require("fs");
const path = require("path");
const cors = require("cors");
const { GoogleGenAI } = require("@google/genai");

const app = express();
app.use(cors());


if (!fs.existsSync("uploads")) {
  fs.mkdirSync("uploads");
}

// Temp storage for uploaded audio
const upload = multer({ dest: "uploads/" });

// Init Gemini client
const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });

// Helper: Convert raw PCM buffer to WAV buffer (Gemini TTS returns raw PCM)
function pcmToWav(pcmBuffer, sampleRate = 24000, channels = 1, bitDepth = 16) {
  const byteRate = (sampleRate * channels * bitDepth) / 8;
  const blockAlign = (channels * bitDepth) / 8;
  const dataSize = pcmBuffer.length;
  const buffer = Buffer.alloc(44 + dataSize);

  buffer.write("RIFF", 0);
  buffer.writeUInt32LE(36 + dataSize, 4);
  buffer.write("WAVE", 8);
  buffer.write("fmt ", 12);
  buffer.writeUInt32LE(16, 16);          // Subchunk1Size
  buffer.writeUInt16LE(1, 20);           // PCM format
  buffer.writeUInt16LE(channels, 22);
  buffer.writeUInt32LE(sampleRate, 24);
  buffer.writeUInt32LE(byteRate, 28);
  buffer.writeUInt16LE(blockAlign, 32);
  buffer.writeUInt16LE(bitDepth, 34);
  buffer.write("data", 36);
  buffer.writeUInt32LE(dataSize, 40);
  pcmBuffer.copy(buffer, 44);

  return buffer;
}

app.post("/api/talk", upload.single("audio"), async (req, res) => {
  try {
    if (!req.file) return res.status(400).json({ error: "No audio file received." });

    console.log("📥 Step 1: Audio received from frontend");

    // ── STEP 1: Upload audio to Gemini Files API ──────────────────────────────
    const fileBuffer = fs.readFileSync(req.file.path);
    const base64Audio = fileBuffer.toString("base64");
    const mimeType = req.file.mimetype || "audio/webm";

    // ── STEP 2: Send audio to gemini-1.5-flash for understanding ──────────────
    console.log("🧠 Step 2: Sending audio to Gemini for understanding...");
    
    const understandingResponse = await ai.models.generateContent({
      model:  "gemini-2.5-flash",
      contents: [
        {
          parts: [
            {
              text: "Listen to this audio carefully. Understand what the user is asking or saying, then give a clear, helpful, and conversational response. Keep it concise (2-4 sentences max).",
            },
            {
              inlineData: {
                mimeType: mimeType,
                data: base64Audio,
              },
            },
          ],
        },
      ],
    });

    const textReply = understandingResponse.candidates[0].content.parts[0].text;
    console.log("💬 Gemini text reply:", textReply);

    // ── STEP 3: Convert text reply to audio using Gemini TTS ──────────────────
    console.log("🔊 Step 3: Converting text to audio using Gemini TTS...");

    const ttsResponse = await ai.models.generateContent({
      model: "gemini-2.5-flash-preview-tts", 
      contents: [
        {
          parts: [
            {
              text: `Say in a warm, friendly, and conversational tone: ${textReply}`,
            },
          ],
        },
      ],
      config: {
        responseModalities: ["AUDIO"],
        speechConfig: {
          voiceConfig: {
            prebuiltVoiceConfig: {
              voiceName: "Aoede", // Breezy and natural-sounding voice
            },
          },
        },
      },
    });

    // ── STEP 4: Extract base64 PCM audio data from TTS response ───────────────
    const audioData =
      ttsResponse.candidates?.[0]?.content?.parts?.[0]?.inlineData?.data;

    if (!audioData) {
      throw new Error("No audio data returned from Gemini TTS.");
    }

    // Convert base64 PCM → Buffer → WAV
    const pcmBuffer = Buffer.from(audioData, "base64");
    const wavBuffer = pcmToWav(pcmBuffer);

    console.log("✅ Step 4: Sending WAV audio back to frontend");

    // ── STEP 5: Send WAV audio back to frontend ───────────────────────────────
    res.set({
      "Content-Type": "audio/wav",
      "Content-Length": wavBuffer.length,
    });
    res.send(wavBuffer);

    // Cleanup temp file
    fs.unlinkSync(req.file.path);
  } catch (error) {
    console.error("❌ Error:", error.message);
    // Clean up on error too
    if (req.file && fs.existsSync(req.file.path)) {
      fs.unlinkSync(req.file.path);
    }
    res.status(500).json({ error: error.message });
  }
});

const PORT = process.env.PORT || 10000;
app.listen(PORT, "0.0.0.0", () => {
  console.log(`✅ Backend running on port ${PORT}`);
});
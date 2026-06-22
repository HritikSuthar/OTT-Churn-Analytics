import express from "express";
import path from "path";
import dotenv from "dotenv";
import { GoogleGenAI } from "@google/genai";
import { createServer as createViteServer } from "vite";

// Load environment variables
dotenv.config();

const app = express();
app.use(express.json());

const PORT = 3000;

// Gemini lazy-loader to prevent startup crashes if missing configuration
let aiClient: GoogleGenAI | null = null;
function getGemini(): GoogleGenAI {
  if (!aiClient) {
    const key = process.env.GEMINI_API_KEY;
    if (!key) {
      throw new Error("GEMINI_API_KEY environment variable is required.");
    }
    aiClient = new GoogleGenAI({
      apiKey: key,
      httpOptions: {
        headers: {
          "User-Agent": "aistudio-build",
        },
      },
    });
  }
  return aiClient;
}

// User dataset interface
interface UserData {
  User_ID: number;
  Watch_Time_Hrs: number;
  Monthly_Cost: number;
  Support_Tickets: number;
  Churn: number; // 0 = Retained, 1 = Churned
  Reason_for_Leaving: string;
  Last_Activity_Days_Ago: number;
  Age: number;
  Device_Type: string;
  Preferred_Genre: string;
  Subscription_Tier: string;
}

// Generate realistic correlated dataset
function generateDataset(size = 100): UserData[] {
  const users: UserData[] = [];
  const devices = ["Mobile", "Smart TV", "Tablet", "Laptop"];
  const genres = ["Sci-Fi", "Comedy", "Drama", "Action", "Horror"];

  for (let i = 0; i < size; i++) {
    const userId = 101 + i;
    const watchTime = Math.floor(Math.random() * 145) + 5; // 5 to 150 Hrs
    const monthlyCost = Math.floor(Math.random() * 11) + 9; // $9 to $20
    const supportTickets = Math.floor(Math.random() * 10); // 0 to 9 tickets
    const lastActivity = Math.floor(Math.random() * 29) + 1; // 1 to 30 days ago
    const age = Math.floor(Math.random() * 48) + 18; // 18 to 65
    const device = devices[Math.floor(Math.random() * devices.length)];
    const genre = genres[Math.floor(Math.random() * genres.length)];

    let subscriptionTier = "Basic";
    if (monthlyCost >= 17) {
      subscriptionTier = "Premium";
    } else if (monthlyCost >= 13) {
      subscriptionTier = "Standard";
    }

    // Correlated churn calculation:
    // Low watch time, high last activity, high support tickets, and high monthly cost increase churn risk.
    let churnProb = 0.05;
    if (watchTime < 35) churnProb += 0.35;
    if (lastActivity > 18) churnProb += 0.25;
    if (supportTickets > 5) churnProb += 0.20;
    if (monthlyCost > 16) churnProb += 0.15;
    if (age > 45) churnProb += 0.05;

    churnProb = Math.min(0.95, Math.max(0.05, churnProb));
    const churn = Math.random() < churnProb ? 1 : 0;

    let reason = "N/A - Retained";
    if (churn === 1) {
      const factors: { reason: string; score: number }[] = [];
      if (supportTickets >= 4) {
        factors.push({
          reason: Math.random() > 0.4 ? "Technical Issues" : "App Crashes",
          score: supportTickets * 1.5,
        });
      }
      if (monthlyCost >= 15) {
        factors.push({ reason: "Price too high", score: (monthlyCost - 10) * 1.2 });
      }
      if (watchTime < 45) {
        factors.push({ reason: "No interesting content", score: (45 - watchTime) * 0.8 });
      }
      factors.push({ reason: "Switched to Competitor", score: 2.5 }); // baseline switch

      // Sort and take the strongest reason
      factors.sort((a, b) => b.score - a.score);
      reason = factors[0].reason;
    }

    users.push({
      User_ID: userId,
      Watch_Time_Hrs: watchTime,
      Monthly_Cost: monthlyCost,
      Support_Tickets: supportTickets,
      Churn: churn,
      Reason_for_Leaving: reason,
      Last_Activity_Days_Ago: lastActivity,
      Age: age,
      Device_Type: device,
      Preferred_Genre: genre,
      Subscription_Tier: subscriptionTier,
    });
  }

  return users;
}

// In-memory data store for live session persistency
let activeDataset = generateDataset(100);

// API URL proxy endpoints:
// Get the current dataset
app.get("/api/users", (req, res) => {
  res.json({ users: activeDataset });
});

// Regenerate dataset with optional custom rules
app.post("/api/users/regenerate", (req, res) => {
  const size = Number(req.body.size) || 100;
  activeDataset = generateDataset(size);
  res.json({ success: true, message: "Dataset regenerated", users: activeDataset });
});

// Request Gemini AI insights
app.post("/api/ai-insights", async (req, res) => {
  try {
    const { totalUsers, churnedUsers, avgWatchTime, topReasons, selectedUser } = req.body;

    let prompt = `You are a Principal OTT Business Strategy Expert & Retention Specialist.
Analyze the following platform analytics and output brief, highly valuable, bulletproof tactical instructions for the product team.

--- PLATFORM RETENTION SUMMARY ---
- Total Measured Cohort: ${totalUsers} users
- Churned Users (Left): ${churnedUsers} users
- Retention Rate: ${(((totalUsers - churnedUsers) / totalUsers) * 100).toFixed(1)}%
- Average User Engagement Watch Time: ${Number(avgWatchTime).toFixed(1)} hours/month
- Top Issues Causing Churn: ${JSON.stringify(topReasons || {})}

`;

    if (selectedUser) {
      prompt += `
--- SPECIFIC HIGH-RISK USER DEEP DIVE ---
- User ID: ${selectedUser.User_ID} (Age: ${selectedUser.Age}, Device: ${selectedUser.Device_Type})
- Watch Time: ${selectedUser.Watch_Time_Hrs} Hrs
- Monthly Cost: $${selectedUser.Monthly_Cost}
- Support Tickets Logged: ${selectedUser.Support_Tickets}
- Days Since Last Active: ${selectedUser.Last_Activity_Days_Ago} days
- Preferred Genre Category: ${selectedUser.Preferred_Genre}
- Churned Status: ${selectedUser.Churn === 1 ? "CHURNED (Reason: " + selectedUser.Reason_for_Leaving + ")" : "RETAINED BUT AT EXTREME RISK"}

Generate specific personal retention advice for this user. What direct automated marketing nudge, price adjustment, technical hotfix, or content recommendation would win them back? Keep the response to 3 precise bullet points. Highly personalized to their metrics!
`;
    } else {
      prompt += `
No customer was selected for deep dive. Please provide a general strategic plan consisting of 3 bullet points with direct operational actions (Technical fixes, pricing structures, or acquisition/content recommendations) based on the overall churn reasons.
`;
    }

    const ai = getGemini();
    const result = await ai.models.generateContent({
      model: "gemini-3.5-flash",
      contents: prompt,
      config: {
        systemInstruction: "You are a professional, direct, metrics-focused OTT product and retention analytics consultant. Output clean, markdown bullet points with no intro/outro filler.",
        temperature: 0.7,
      }
    });

    res.json({ success: true, insight: result.text || "No insights generated." });
  } catch (error: any) {
    console.error("Gemini API error:", error);
    res.json({
      success: false,
      error: error.message || "Failed to query Gemini AI. Make sure GEMINI_API_KEY is configured in Settings.",
    });
  }
});

// Setup Vite development server or production build static paths
async function start() {
  if (process.env.NODE_ENV !== "production") {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(process.cwd(), "dist");
    app.use(express.static(distPath));
    app.get("*", (req, res) => {
      res.sendFile(path.join(distPath, "index.html"));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`OTT Analytics Dashboard Server running on http://localhost:${PORT}`);
  });
}

start();

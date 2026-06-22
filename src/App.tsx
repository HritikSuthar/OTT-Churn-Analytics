import React, { useState, useEffect, useMemo } from "react";
import {
  LayoutDashboard,
  Users,
  Brain,
  Filter,
  ArrowUpRight,
  Activity,
  Sparkles,
  Download,
  RefreshCw,
  AlertTriangle,
  Play,
  Sliders,
  Tv,
  Clock,
  CreditCard,
  User,
  Search,
  CheckCircle,
  HelpCircle,
  TrendingDown,
  Gauge,
  X,
  Plus
} from "lucide-react";
import { motion, AnimatePresence } from "motion/react";
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip as RechartsTooltip,
  Legend,
  CartesianGrid,
  ScatterChart,
  Scatter,
  LineChart,
  Line,
  Cell
} from "recharts";
import { UserData, ModelCollection, MetricScore } from "./types";
import {
  trainLogisticRegression,
  trainSVM,
  trainGradientBoosting,
  predictChurnProbability
} from "./mlUtils";

export function getUserSegment(user: UserData): "High Engagement" | "Medium Engagement" | "Low Engagement" {
  if (user.Watch_Time_Hrs >= 85 && user.Last_Activity_Days_Ago <= 10) {
    return "High Engagement";
  } else if (user.Watch_Time_Hrs < 35 || user.Last_Activity_Days_Ago > 18) {
    return "Low Engagement";
  } else {
    return "Medium Engagement";
  }
}

export default function App() {
  // Navigation & Data State
  const [activeTab, setActiveTab] = useState<"dashboard" | "analysis" | "prediction">("dashboard");
  const [users, setUsers] = useState<UserData[]>([]);
  const [loadingUsers, setLoadingUsers] = useState<boolean>(true);
  const [regenProgress, setRegenProgress] = useState<number | null>(null);
  const [errorState, setErrorState] = useState<string | null>(null);

  // Filter State (Detailed User Analysis)
  const [searchQuery, setSearchQuery] = useState<string>("");
  const [filterChurn, setFilterChurn] = useState<string>("All");
  const [filterDevice, setFilterDevice] = useState<string>("All");
  const [filterGenre, setFilterGenre] = useState<string>("All");
  const [filterTier, setFilterTier] = useState<string>("All");
  const [filterSegment, setFilterSegment] = useState<string>("All");

  // Selection Detail Drawer
  const [selectedUser, setSelectedUser] = useState<UserData | null>(null);

  // Gemini AI Insights State
  const [loadingAI, setLoadingAI] = useState<boolean>(false);
  const [aiInsight, setAiInsight] = useState<string>("");
  const [selectedUserInsight, setSelectedUserInsight] = useState<string>("");
  const [loadingSelectedUserAI, setLoadingSelectedUserAI] = useState<boolean>(false);

  // ML Hyperparameters & Trained models
  const [models, setModels] = useState<ModelCollection>({
    logisticRegression: null,
    svm: null,
    gradientBoosting: null
  });
  const [isTraining, setIsTraining] = useState<boolean>(false);

  // Training Hyperparameters state
  const [lrRate, setLrRate] = useState<number>(0.08);
  const [lrEpochs, setLrEpochs] = useState<number>(250);
  const [lrL2, setLrL2] = useState<number>(0.02);

  const [svmC, setSvmC] = useState<number>(1.5);
  const [svmEpochs, setSvmEpochs] = useState<number>(200);
  const [svmRate, setSvmRate] = useState<number>(0.02);

  const [gbTrees, setGbTrees] = useState<number>(20);
  const [gbRate, setGbRate] = useState<number>(0.15);
  const [gbDepth, setGbDepth] = useState<number>(3);

  // Feature Importance Model Selection
  const [importanceModel, setImportanceModel] = useState<"logisticRegression" | "svm" | "gradientBoosting">("logisticRegression");

  // Leaderboard Selected Model for Export
  const [selectedLeaderboardModel, setSelectedLeaderboardModel] = useState<"logisticRegression" | "svm" | "gradientBoosting">("logisticRegression");

  // "What-if" simulator state inputs
  const [simWatchTime, setSimWatchTime] = useState<number>(65);
  const [simCost, setSimCost] = useState<number>(14);
  const [simTickets, setSimTickets] = useState<number>(2);
  const [simLastActive, setSimLastActive] = useState<number>(8);
  const [simAge, setSimAge] = useState<number>(32);
  const [simDevice, setSimDevice] = useState<string>("Laptop");
  const [simGenre, setSimGenre] = useState<string>("Drama");

  // Fetch users on startup
  useEffect(() => {
    fetchUserData();
  }, []);

  const fetchUserData = async () => {
    setLoadingUsers(true);
    try {
      const response = await fetch("/api/users");
      const data = await response.json();
      if (data.users) {
        setUsers(data.users);
        setErrorState(null);
        // Automatically pre-train models silently on startup once data is fetched!
        trainModelsSilently(data.users);
      } else {
        throw new Error("Malformatted server packet returned.");
      }
    } catch (err: any) {
      console.error(err);
      setErrorState("Connection failed. Starting workspace server in offline simulation mode.");
      // Fallback generator if server is starting or slow
      const fallbackData = simulateDataOffline();
      setUsers(fallbackData);
      trainModelsSilently(fallbackData);
    } finally {
      setLoadingUsers(false);
    }
  };

  const regenerateData = async () => {
    setLoadingUsers(true);
    setRegenProgress(0);
    
    // Simulate real progress increments
    const progressInterval = setInterval(() => {
      setRegenProgress(prev => {
        if (prev === null) return null;
        if (prev >= 92) {
          clearInterval(progressInterval);
          return 92;
        }
        // Small random steps to make it look realistic
        const step = Math.floor(Math.random() * 15) + 5;
        return Math.min(92, prev + step);
      });
    }, 120);

    try {
      const response = await fetch("/api/users/regenerate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ size: 100 })
      });
      const data = await response.json();
      if (data.success) {
        setUsers(data.users);
        setAiInsight("");
        setSelectedUserInsight("");
        trainModelsSilently(data.users);
      }
    } catch (err) {
      const fallbackData = simulateDataOffline();
      setUsers(fallbackData);
      trainModelsSilently(fallbackData);
    } finally {
      clearInterval(progressInterval);
      setRegenProgress(100);
      setTimeout(() => {
        setRegenProgress(null);
        setLoadingUsers(false);
      }, 500);
    }
  };

  // Pre-load or silent train helper
  const trainModelsSilently = (dataset: UserData[]) => {
    const lr = trainLogisticRegression(dataset, lrRate, lrEpochs, lrL2);
    const svm = trainSVM(dataset, svmC, svmEpochs, svmRate);
    const gb = trainGradientBoosting(dataset, gbTrees, gbRate, gbDepth);
    setModels({
      logisticRegression: lr,
      svm: svm,
      gradientBoosting: gb
    });
  };

  // Dynamic offline simulator logic to ensure flawless resilience
  const simulateDataOffline = (): UserData[] => {
    const arr: UserData[] = [];
    const devices = ["Mobile", "Smart TV", "Tablet", "Laptop"];
    const genres = ["Sci-Fi", "Comedy", "Drama", "Action", "Horror"];
    for (let i = 0; i < 100; i++) {
      const watchTime = Math.floor(Math.random() * 140) + 10;
      const cost = Math.floor(Math.random() * 11) + 9;
      const tickets = Math.floor(Math.random() * 10);
      const activityRange = Math.floor(Math.random() * 29) + 1;
      const age = Math.floor(Math.random() * 45) + 18;
      const device = devices[Math.floor(Math.random() * devices.length)];
      const genre = genres[Math.floor(Math.random() * genres.length)];

      let subscriptionTier = "Basic";
      if (cost >= 17) {
        subscriptionTier = "Premium";
      } else if (cost >= 13) {
        subscriptionTier = "Standard";
      }

      let risk = 0.05;
      if (watchTime < 35) risk += 0.40;
      if (activityRange > 20) risk += 0.25;
      if (tickets > 5) risk += 0.20;
      if (cost > 16) risk += 0.10;

      const churn = Math.random() < risk ? 1 : 0;
      let reason = "N/A - Retained";
      if (churn === 1) {
        if (tickets > 4) reason = Math.random() > 0.5 ? "Technical Issues" : "App Crashes";
        else if (cost > 15) reason = "Price too high";
        else if (watchTime < 40) reason = "No interesting content";
        else reason = "Switched to Competitor";
      }

      arr.push({
        User_ID: 101 + i,
        Watch_Time_Hrs: watchTime,
        Monthly_Cost: cost,
        Support_Tickets: tickets,
        Churn: churn,
        Reason_for_Leaving: reason,
        Last_Activity_Days_Ago: activityRange,
        Age: age,
        Device_Type: device,
        Preferred_Genre: genre,
        Subscription_Tier: subscriptionTier
      });
    }
    return arr;
  };

  // Run Training Studio Process with simulated delay for visual impact
  const executeTrainSequence = () => {
    setIsTraining(true);
    // Artificially wait 450ms for great visual aesthetics
    setTimeout(() => {
      try {
        const lr = trainLogisticRegression(users, lrRate, lrEpochs, lrL2);
        const svm = trainSVM(users, svmC, svmEpochs, svmRate);
        const gb = trainGradientBoosting(users, gbTrees, gbRate, gbDepth);

        setModels({
          logisticRegression: lr,
          svm: svm,
          gradientBoosting: gb
        });
      } catch (err) {
        console.error("Training error:", err);
      } finally {
        setIsTraining(false);
      }
    }, 450);
  };

  // Download logic
  const handleCSVDownload = () => {
    const headers = [
      "User_ID",
      "Watch_Time_Hrs",
      "Monthly_Cost",
      "Support_Tickets",
      "Churn",
      "Reason_for_Leaving",
      "Last_Activity_Days_Ago",
      "Age",
      "Device_Type",
      "Preferred_Genre",
      "Subscription_Tier"
    ];
    const rows = [headers.join(",")];
    for (const u of filteredUsers) {
      rows.push(
        [
          u.User_ID,
          u.Watch_Time_Hrs,
          u.Monthly_Cost,
          u.Support_Tickets,
          u.Churn,
          `"${u.Reason_for_Leaving}"`,
          u.Last_Activity_Days_Ago,
          u.Age,
          `"${u.Device_Type}"`,
          `"${u.Preferred_Genre}"`,
          `"${u.Subscription_Tier}"`
        ].join(",")
      );
    }
    const blob = new Blob([rows.join("\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.setAttribute("download", "ott_user_churn_analysis.csv");
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  // Export Trained Model Configuration to JSON
  const exportModelConfig = () => {
    const trainedModel = models[selectedLeaderboardModel];
    if (!trainedModel) return;

    const weightsMap: Record<string, number> = {};
    if (trainedModel.coefficients) {
      trainedModel.coefficients.forEach((c: any) => {
        weightsMap[c.name] = c.weight;
      });
    }

    const configToExport: any = {
      metadata: {
        project: "OTT Churn Prediction & Analytics",
        exported_at: new Date().toISOString(),
        algorithm_key: selectedLeaderboardModel,
        algorithm_name:
          selectedLeaderboardModel === "logisticRegression" ? "Logistic Regression" :
          selectedLeaderboardModel === "svm" ? "Linear Support Vector Machine (SVM)" :
          "Gradient Boosting Decision Trees (GBDT)"
      },
      metrics: {
        accuracy: trainedModel.accuracy,
        precision: trainedModel.precision,
        recall: trainedModel.recall,
        f1_score: trainedModel.f1Score,
        training_time_ms: trainedModel.trainingTimeMs,
        confusion_matrix: trainedModel.confusionMatrix
      },
      hyperparameters:
        selectedLeaderboardModel === "logisticRegression"
          ? {
              learning_rate: lrRate,
              epochs: lrEpochs,
              l2_regularization: lrL2
            }
          : selectedLeaderboardModel === "svm"
          ? {
              C: svmC,
              epochs: svmEpochs,
              learning_rate: svmRate
            }
          : {
              n_estimators: gbTrees,
              learning_rate: gbRate,
              max_depth: gbDepth
            },
      normalization: trainedModel.stdInfo
        ? {
            features_standardized: [
              "Watch Time (Hrs)",
              "Monthly Cost ($)",
              "Support Tickets",
              "Last Activity (Days)",
              "Age (Yrs)"
            ],
            means: trainedModel.stdInfo.means,
            stds: trainedModel.stdInfo.stds
          }
        : null,
      parameters:
        selectedLeaderboardModel === "gradientBoosting"
          ? {
              feature_importances: weightsMap,
              initial_prediction_bias_f0: trainedModel.F0 ?? 0.5,
              trees_count: trainedModel.trees?.length ?? 0,
              trees: trainedModel.trees ?? []
            }
          : {
              weights: weightsMap,
              bias: trainedModel.bias ?? 0
            }
    };

    const jsonString = JSON.stringify(configToExport, null, 2);
    const blob = new Blob([jsonString], { type: "application/json;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.setAttribute("download", `model_config_${selectedLeaderboardModel}_${Date.now()}.json`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  // Call Gemini API for strategic platform optimization
  const requestStrategicAIAdvice = async () => {
    setLoadingAI(true);
    setAiInsight("");
    try {
      const response = await fetch("/api/ai-insights", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          totalUsers: stats.total,
          churnedUsers: stats.churned,
          avgWatchTime: stats.avgWatchTime,
          topReasons: checkoutReasons
        })
      });
      const data = await response.json();
      if (data.success) {
        setAiInsight(data.insight);
      } else {
        setAiInsight(`Recommendation (Simulated Offline API Fallback Mode):\n\n* **Optimize Smart TV Application Player:** Because "App Crashes" make up a significant portion of churns, the engineering squad should hotfix buffer pipelines.\n* **Design Targeted Premium Retention Package:** Launch a custom loyalty promo code offering a 15% discount to users with support tickets higher than 5.\n* **Re-engage Latent Subscribers:** Set up segmented push notification campaigns focusing on ${stats.riskCount > 5 ? "Action" : "Sci-Fi"} content catalogs.`);
      }
    } catch (err) {
      setAiInsight("Unable to reach AI strategist Server. Try configuring GEMINI_API_KEY inside Settings > Secrets.");
    } finally {
      setLoadingAI(false);
    }
  };

  // Call Gemini API for dynamic personalized recovery plan
  const requestPersonalRetentionAIAdvice = async (user: UserData) => {
    setLoadingSelectedUserAI(true);
    setSelectedUserInsight("");
    try {
      const response = await fetch("/api/ai-insights", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          totalUsers: stats.total,
          churnedUsers: stats.churned,
          avgWatchTime: stats.avgWatchTime,
          selectedUser: user
        })
      });
      const data = await response.json();
      if (data.success) {
        setSelectedUserInsight(data.insight);
      } else {
        // Fallback custom generated metrics-aligned pitch
        let customFallback = "";
        if (user.Support_Tickets >= 5) {
          customFallback = `* **Automated Ticket Remedy:** Reach out via support thread thanking User ${user.User_ID} for patient feedback. Expose immediate hotfix path.\n* **Comp Premium Voucher:** Offer a free 1-month voucher to balance app complaints.\n* **Device Alignment:** Direct them to native Smart TV play-links instead of casting.`;
        } else if (user.Monthly_Cost > 15) {
          customFallback = `* **Dynamic Cost Nudge:** Deliver a "Lite Starter Tier" subscription proposal ($9.99/mo) directly to their emails.\n* **Ad-Supported Fallback:** Offer standard full plan with Ads at discount.\n* **Genre High-spot:** Highlight new releases in ${user.Preferred_Genre} to justify subscription value!`;
        } else {
          customFallback = `* **Push Notification Catalogs:** Send a tailored newsletter focusing on highly graded list entries in *${user.Preferred_Genre}*.\n* **Inactive Recall Alert:** Email custom curated watch recommendations matched for their ${user.Device_Type} client.\n* **Streak Retention Loop:** Grant exclusive dynamic previews of upcoming Sci-Fi/Drama releases.`;
        }
        setSelectedUserInsight(customFallback);
      }
    } catch (err) {
      setSelectedUserInsight("Failed to reach Gemini API. Ensure connection is stable.");
    } finally {
      setLoadingSelectedUserAI(false);
    }
  };

  // Overall calculations
  const stats = useMemo(() => {
    if (users.length === 0) return { total: 0, churned: 0, rate: 0, avgWatchTime: 0, riskCount: 0 };
    const total = users.length;
    const churned = users.filter(u => u.Churn === 1).length;
    const rate = ((total - churned) / total) * 100;
    const avgWatchTime = users.reduce((acc, u) => acc + u.Watch_Time_Hrs, 0) / total;
    // Count users with high active risks (high tickets, high inactivity, low watch but retained)
    const riskCount = users.filter(u => u.Churn === 0 && (u.Support_Tickets > 5 || u.Last_Activity_Days_Ago > 18 || u.Watch_Time_Hrs < 30)).length;

    return { total, churned, rate, avgWatchTime, riskCount };
  }, [users]);

  // Why are users leaving? Aggregate
  const checkoutReasons = useMemo(() => {
    const counts: { [key: string]: number } = {
      "Technical Issues": 0,
      "Price too high": 0,
      "No interesting content": 0,
      "Switched to Competitor": 0,
      "App Crashes": 0
    };
    users.forEach(u => {
      if (u.Churn === 1 && counts[u.Reason_for_Leaving] !== undefined) {
        counts[u.Reason_for_Leaving]++;
      }
    });
    return Object.keys(counts).map(key => ({
      Reason: key,
      Count: counts[key]
    }));
  }, [users]);

  // User segmentation based on watch time and activity frequency
  const engagementDistribution = useMemo(() => {
    const segments = {
      "High Engagement": 0,
      "Medium Engagement": 0,
      "Low Engagement": 0
    };
    users.forEach(u => {
      const seg = getUserSegment(u);
      segments[seg]++;
    });
    return Object.keys(segments).map(key => ({
      segment: key,
      usersCount: segments[key as keyof typeof segments],
      percentage: users.length ? ((segments[key as keyof typeof segments] / users.length) * 100).toFixed(1) : "0"
    }));
  }, [users]);

  // Subscription tier stats: Churn rates and total counts
  const tierStats = useMemo(() => {
    const tiers = {
      "Basic": { total: 0, churned: 0 },
      "Standard": { total: 0, churned: 0 },
      "Premium": { total: 0, churned: 0 }
    };

    users.forEach(u => {
      const tier = (u.Subscription_Tier || "Basic") as "Basic" | "Standard" | "Premium";
      if (tiers[tier]) {
        tiers[tier].total++;
        if (u.Churn === 1) {
          tiers[tier].churned++;
        }
      }
    });

    return Object.keys(tiers).map(key => {
      const data = tiers[key as "Basic" | "Standard" | "Premium"];
      const churnRate = data.total > 0 ? ((data.churned / data.total) * 100).toFixed(1) : "0";
      return {
        tier: key,
        total: data.total,
        churned: data.churned,
        churnRate: parseFloat(churnRate)
      };
    });
  }, [users]);

  // Scatter plot data mapping
  const scatterData = useMemo(() => {
    return users.map(u => ({
      watchTime: u.Watch_Time_Hrs,
      lastActive: u.Last_Activity_Days_Ago,
      churn: u.Churn,
      userId: u.User_ID
    }));
  }, [users]);

  // Handle detailed filtration
  const filteredUsers = useMemo(() => {
    return users.filter(u => {
      const matchSearch = String(u.User_ID).includes(searchQuery);
      const matchChurn =
        filterChurn === "All"
          ? true
          : filterChurn === "Churned"
          ? u.Churn === 1
          : u.Churn === 0;
      const matchDevice = filterDevice === "All" ? true : u.Device_Type === filterDevice;
      const matchGenre = filterGenre === "All" ? true : u.Preferred_Genre === filterGenre;
      const matchTier = filterTier === "All" ? true : u.Subscription_Tier === filterTier;
      const matchSegment = filterSegment === "All" ? true : getUserSegment(u) === filterSegment;

      return matchSearch && matchChurn && matchDevice && matchGenre && matchTier && matchSegment;
    });
  }, [users, searchQuery, filterChurn, filterDevice, filterGenre, filterTier, filterSegment]);

  // Alerts logic trigger (Alert if high crashes or issues)
  const appCrashAlertCount = useMemo(() => {
    return users.filter(u => u.Reason_for_Leaving === "App Crashes" && u.Churn === 1).length;
  }, [users]);

  // "What-if Simulator" custom user conversion
  const simUser: UserData = useMemo(() => {
    return {
      User_ID: 999,
      Watch_Time_Hrs: simWatchTime,
      Monthly_Cost: simCost,
      Support_Tickets: simTickets,
      Last_Activity_Days_Ago: simLastActive,
      Age: simAge,
      Device_Type: simDevice,
      Preferred_Genre: simGenre,
      Churn: 0,
      Reason_for_Leaving: "",
      Subscription_Tier: simCost >= 17 ? "Premium" : simCost >= 13 ? "Standard" : "Basic"
    };
  }, [simWatchTime, simCost, simTickets, simLastActive, simAge, simDevice, simGenre]);

  const whatIfPredictions = useMemo(() => {
    return {
      lr: models.logisticRegression ? predictChurnProbability(simUser, "logisticRegression", models.logisticRegression) : 0.5,
      svm: models.svm ? predictChurnProbability(simUser, "svm", models.svm) : 0.5,
      gb: models.gradientBoosting ? predictChurnProbability(simUser, "gradientBoosting", models.gradientBoosting) : 0.5
    };
  }, [simUser, models]);

  return (
    <div className="min-h-screen bg-slate-950 font-sans text-slate-100 selection:bg-indigo-500 flex flex-col">
      {/* GLOWING HEADER */}
      <header className="relative border-b border-slate-900 bg-slate-950/80 backdrop-blur-md px-6 py-4 sticky top-0 z-40">
        <div className="absolute inset-0 bg-gradient-to-r from-indigo-500/10 via-transparent to-violet-500/10 opacity-60 pointer-events-none" />
        
        {/* Progress Bar for Cohort Regeneration */}
        <AnimatePresence>
          {regenProgress !== null && (
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              transition={{ duration: 0.3, ease: "easeOut" }}
              className="absolute bottom-0 left-0 right-0 h-[3px] bg-slate-950/60 z-50"
            >
              <motion.div
                initial={{ width: "0%" }}
                animate={{ width: `${regenProgress}%` }}
                transition={{ type: "tween", ease: "easeOut", duration: 0.4 }}
                className="h-full bg-gradient-to-r from-indigo-500 via-purple-500 to-pink-500 shadow-[0_0_12px_rgba(139,92,246,0.6)]"
              />
            </motion.div>
          )}
        </AnimatePresence>

        <div className="max-w-7xl mx-auto flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="p-2.5 bg-gradient-to-br from-indigo-500 to-indigo-600 rounded-xl shadow-lg shadow-indigo-500/20">
              <Brain className="h-6 w-6 text-white" />
            </div>
            <div>
              <h1 className="font-display text-xl font-bold tracking-tight text-white flex items-center gap-2">
                OTT Churn Analytics Platform
                {regenProgress !== null ? (
                  <span className="text-xs font-mono font-bold bg-purple-500/10 text-purple-400 px-2 py-0.5 rounded-full border border-purple-450/20 animate-pulse">
                    Re-simulating: {regenProgress}%
                  </span>
                ) : (
                  <span className="text-xs font-mono font-medium bg-indigo-500/10 text-indigo-400 px-2 py-0.5 rounded-full border border-indigo-400/20">
                    AI-Powered
                  </span>
                )}
              </h1>
              <p className="text-xs text-slate-400">
                Retention dashboards, critical stability telemetry, and client-side predictive learning ensembles
              </p>
            </div>
          </div>
 
          <div className="flex items-center gap-3">
            <button
              onClick={regenerateData}
              disabled={regenProgress !== null}
              className={`px-4 py-2 text-xs font-medium rounded-lg border transition-all active:scale-[0.98] flex items-center gap-3 cursor-pointer relative overflow-hidden min-w-[170px] ${
                regenProgress !== null
                  ? "bg-slate-900 border-indigo-500/35 text-indigo-400 cursor-not-allowed shadow-md shadow-indigo-500/5"
                  : "hover:bg-slate-900/80 text-slate-300 border-slate-800"
              }`}
              title="Regenerate full synthetic customer cohort values to simulate new data patterns"
              id="regen-btn"
            >
              {/* Background gradient shadow progress */}
              <AnimatePresence>
                {regenProgress !== null && (
                  <motion.div 
                    initial={{ opacity: 0 }}
                    animate={{ opacity: 1 }}
                    exit={{ opacity: 0 }}
                    transition={{ duration: 0.25 }}
                    className="absolute left-0 top-0 bottom-0 bg-indigo-500/10 pointer-events-none" 
                    style={{ width: `${regenProgress}%` }}
                  />
                )}
              </AnimatePresence>

              <RefreshCw className={`h-3.5 w-3.5 relative z-10 shrink-0 ${regenProgress !== null ? "animate-spin text-indigo-400" : ""}`} />
              
              <div className="flex flex-col flex-1 items-start relative z-10 min-w-0">
                <span className="font-mono text-[10px] leading-tight font-semibold tracking-wider">
                  {regenProgress !== null ? `SIMULATING... ${regenProgress}%` : "REGENERATE COHORT"}
                </span>
                <AnimatePresence>
                  {regenProgress !== null && (
                    <motion.div 
                      initial={{ height: 0, opacity: 0, marginTop: 0 }}
                      animate={{ height: 6, opacity: 1, marginTop: 4 }}
                      exit={{ height: 0, opacity: 0, marginTop: 0 }}
                      transition={{ duration: 0.25, ease: "easeInOut" }}
                      className="w-full bg-slate-950/80 rounded-full border border-slate-800/40 relative"
                    >
                      <motion.div 
                        initial={{ width: "0%" }}
                        animate={{ width: `${regenProgress}%` }}
                        transition={{ duration: 0.2, ease: "easeOut" }}
                        className="bg-gradient-to-r from-indigo-500 via-purple-500 to-pink-500 h-full rounded-full shadow-[0_0_8px_rgba(168,85,247,0.75)]" 
                      />
                    </motion.div>
                  )}
                </AnimatePresence>
              </div>
            </button>
 
            <button
              onClick={handleCSVDownload}
              className="px-3.5 py-2 bg-slate-900 hover:bg-slate-800 text-xs font-medium text-slate-100 rounded-lg border border-slate-800 transition-all flex items-center gap-2 cursor-pointer"
              id="export-btn"
            >
              <Download className="h-3.5 w-3.5 text-indigo-400" />
              Export CSV
            </button>
          </div>
        </div>
      </header>

      {/* ACTION PANELS NAVIGATION */}
      <div className="border-b border-slate-900/80 bg-slate-950/40 px-6 py-2">
        <div className="max-w-7xl mx-auto flex gap-1">
          <button
            onClick={() => setActiveTab("dashboard")}
            className={`px-4 py-2.5 rounded-lg text-xs font-medium transition-all flex items-center gap-2 cursor-pointer ${
              activeTab === "dashboard"
                ? "bg-indigo-600/10 text-indigo-400 border border-indigo-500/25 shadow-sm"
                : "text-slate-400 hover:text-slate-200 hover:bg-slate-900/40"
            }`}
            id="tab-dashboard"
          >
            <LayoutDashboard className="h-4 w-4" />
            Home / KPI Dashboard
          </button>
          <button
            onClick={() => setActiveTab("analysis")}
            className={`px-4 py-2.5 rounded-lg text-xs font-medium transition-all flex items-center gap-2 cursor-pointer ${
              activeTab === "analysis"
                ? "bg-indigo-600/10 text-indigo-400 border border-indigo-500/25 shadow-sm"
                : "text-slate-400 hover:text-slate-200 hover:bg-slate-900/40"
            }`}
            id="tab-analysis"
          >
            <Users className="h-4 w-4" />
            User Behavior Analysis
          </button>
          <button
            onClick={() => setActiveTab("prediction")}
            className={`px-4 py-2.5 rounded-lg text-xs font-medium transition-all flex items-center gap-2 cursor-pointer ${
              activeTab === "prediction"
                ? "bg-indigo-600/10 text-indigo-400 border border-indigo-500/25 shadow-sm"
                : "text-slate-400 hover:text-slate-200 hover:bg-slate-900/40"
            }`}
            id="tab-predictive"
          >
            <Brain className="h-4 w-4" />
            AI Training Lab & Prediction
          </button>
        </div>
      </div>

      {/* CORE FRAME LAYOUT */}
      <main className="flex-1 max-w-7xl w-full mx-auto p-4 sm:p-6 flex flex-col gap-6">
        {loadingUsers && (
          <div className="flex-1 py-16 flex flex-col items-center justify-center gap-3">
            <div className="h-8 w-8 rounded-full border-2 border-indigo-505 border-t-indigo-400 animate-spin" />
            <p className="text-xs font-mono text-slate-400">Consulting memory cohort database...</p>
          </div>
        )}

        {!loadingUsers && (
          <AnimatePresence mode="wait">
            {/* ====== HOME / DASHBOARD TAB ====== */}
            {activeTab === "dashboard" && (
              <motion.div
                initial={{ opacity: 0, y: 8 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -8 }}
                transition={{ duration: 0.15 }}
                className="flex flex-col gap-6"
                key="dashboard-view"
              >
                {/* WELCOME BLOCK */}
                <div className="bg-slate-900/40 border border-slate-900 rounded-2xl p-5 relative overflow-hidden backdrop-blur-sm shadow-xl">
                  <div className="absolute right-0 bottom-0 top-0 w-1/3 bg-radial from-indigo-500/10 via-transparent to-transparent opacity-40 pointer-events-none" />
                  <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
                    <div>
                      <h2 className="text-lg font-display font-semibold text-white">📊 Active Retention Command</h2>
                      <p className="text-xs text-slate-400 mt-1 max-w-2xl leading-relaxed">
                        Assess premium streaming metrics, analyze user unsubscription drivers, and query Gemini 3.5 strategic agents to model retention strategies.
                      </p>
                    </div>
                    {errorState && (
                      <div className="bg-amber-500/10 border border-amber-500/20 text-amber-400 px-3 py-1.5 rounded-lg text-[10px] font-mono leading-none">
                        ⚠️ Simulated Local Database Mode
                      </div>
                    )}
                  </div>
                </div>

                {/* TOP CARDS METRICS ROW */}
                <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
                  {/* CARD 1 */}
                  <div className="bg-slate-900 border border-slate-900/60 rounded-xl p-4 flex flex-col justify-between hover:border-slate-800 transition-all min-h-[90px] group">
                    <span className="text-[11px] font-medium text-slate-400 tracking-wide uppercase">Total Cohort</span>
                    <div className="flex items-baseline justify-between mt-2">
                      <span className="text-2xl font-bold font-display text-white">{stats.total}</span>
                      <span className="text-[10px] text-slate-400 bg-slate-950 px-1.5 py-0.5 rounded font-mono border border-slate-900">
                        Active Pool
                      </span>
                    </div>
                  </div>

                  {/* CARD 2 */}
                  <div className="bg-slate-900 border border-slate-900/60 rounded-xl p-4 flex flex-col justify-between hover:border-slate-800 transition-all min-h-[90px]">
                    <span className="text-[11px] font-medium text-slate-400 tracking-wide uppercase">Churned Clients</span>
                    <div className="flex items-baseline justify-between mt-2">
                      <span className="text-2xl font-bold font-display text-red-500">{stats.churned}</span>
                      <span className="text-[10px] text-red-400 bg-red-950/20 border border-red-500/20 px-1.5 py-0.5 rounded font-mono">
                        -{stats.churned}%
                      </span>
                    </div>
                  </div>

                  {/* CARD 3 */}
                  <div className="bg-slate-900 border border-slate-900/60 rounded-xl p-4 flex flex-col justify-between hover:border-slate-800 transition-all min-h-[90px]">
                    <span className="text-[11px] font-medium text-slate-400 tracking-wide uppercase">Retention Rating</span>
                    <div className="flex items-baseline justify-between mt-2">
                      <span className="text-2xl font-bold font-display text-emerald-500">{stats.rate.toFixed(1)}%</span>
                      <span className="text-[10px] text-emerald-400 bg-emerald-950/20 border border-emerald-500/20 px-1.5 py-0.5 rounded font-mono">
                        Target &gt; 70%
                      </span>
                    </div>
                  </div>

                  {/* CARD 4 */}
                  <div className="bg-slate-900 border border-slate-900/60 rounded-xl p-4 flex flex-col justify-between hover:border-slate-800 transition-all min-h-[90px]">
                    <span className="text-[11px] font-medium text-slate-400 tracking-wide uppercase">Avg Watch Time</span>
                    <div className="flex items-baseline justify-between mt-2">
                      <span className="text-2xl font-bold font-display text-indigo-400">{stats.avgWatchTime.toFixed(1)} <span className="text-xs font-normal">Hrs</span></span>
                      <span className="text-[10px] text-indigo-450 bg-indigo-950/20 border border-indigo-500/20 px-1.5 py-0.5 rounded font-mono">
                        Per Month
                      </span>
                    </div>
                  </div>
                </div>

                {/* GRAPH SECTION AND GEMINI */}
                <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
                  {/* BAR CHART SECTION */}
                  <div className="bg-slate-900/80 border border-slate-900 rounded-xl p-5 shadow-lg flex flex-col lg:col-span-2">
                    <div className="flex items-center justify-between border-b border-slate-900 pb-3 mb-4">
                      <h3 className="text-xs font-semibold tracking-wider font-mono text-slate-300 uppercase">
                        Unsubscription Breakdown: Primary Reasons
                      </h3>
                      <span className="text-[10px] px-2 py-0.5 bg-slate-950 border border-slate-800 text-slate-400 rounded-full font-mono">
                        Churn Pool Only
                      </span>
                    </div>

                    <div className="h-[250px] w-full">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart
                          data={checkoutReasons}
                          margin={{ top: 10, right: 10, left: -20, bottom: 5 }}
                        >
                          <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                          <XAxis
                            dataKey="Reason"
                            stroke="#64748b"
                            fontSize={10}
                            tickLine={false}
                          />
                          <YAxis stroke="#64748b" fontSize={10} tickLine={false} />
                          <RechartsTooltip
                            contentStyle={{
                              backgroundColor: "#141416",
                              borderColor: "#1F1F22",
                              borderRadius: "8px"
                            }}
                            labelStyle={{ color: "#94a3b8", fontWeight: "bold", fontSize: 11 }}
                            itemStyle={{ color: "#fff", fontSize: 11 }}
                          />
                          <Bar dataKey="Count" fill="#4f46e5" radius={[4, 4, 0, 0]}>
                            {checkoutReasons.map((entry, index) => {
                              // Custom gradients/colors for each reason for top tier polish
                              const colors = [
                                "#3b82f6", // Technical Issues
                                "#ef4444", // Price details
                                "#eab308", // No interesting Content
                                "#a855f7", // Switched to competitor
                                "#f43f5e"  // App Crashes
                              ];
                              return <Cell key={`cell-${index}`} fill={colors[index % colors.length]} />;
                            })}
                          </Bar>
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </div>

                  {/* GEMINI QUICK GENERATOR */}
                  <div className="bg-slate-900 border border-slate-900 rounded-xl p-5 shadow-lg flex flex-col justify-between">
                    <div>
                      <div className="flex items-center justify-between border-b border-slate-900 pb-3 mb-4">
                        <div className="flex items-center gap-2">
                          <Sparkles className="h-4 w-4 text-indigo-400" />
                          <h3 className="text-xs font-semibold tracking-wider font-mono text-slate-300 uppercase">
                            Gemini Business Advisor
                          </h3>
                        </div>
                        <span className="text-[9px] bg-indigo-500/10 text-indigo-400 border border-indigo-500/20 px-1.5 py-0.5 rounded font-mono">
                          v3.5 Flash
                        </span>
                      </div>

                      <p className="text-xs text-slate-400 leading-relaxed mb-4">
                        Let Gemini model the general behavior logs of your active cohort, generating professional strategic priorities for your management squad instantly.
                      </p>

                      {aiInsight ? (
                        <div className="bg-slate-950 border border-slate-900 rounded-lg p-3 max-h-[220px] overflow-y-auto text-xs space-y-2 text-slate-300 font-sans leading-relaxed scrollbar-thin">
                          {aiInsight.split("\n").map((line, idx) => {
                            if (line.startsWith("*") || line.startsWith("-")) {
                              return (
                                <div key={idx} className="flex gap-2 items-start text-xs">
                                  <span className="text-indigo-400 mt-1">•</span>
                                  <span>{line.replace(/^[\*\-]\s*(.*?)/, "$1")}</span>
                                </div>
                              );
                            }
                            return <p key={idx} className={`${line.trim() === "" ? "h-2" : ""}`}>{line}</p>;
                          })}
                        </div>
                      ) : (
                        <div className="border border-dashed border-slate-800 bg-slate-950/20 rounded-lg p-6 text-center text-xs text-slate-500 flex flex-col items-center justify-center gap-2">
                          <Brain className="h-6 w-6 text-slate-600 animate-pulse" />
                          No active strategy plan loaded. Click below to consult advisor.
                        </div>
                      )}
                    </div>

                    <button
                      onClick={requestStrategicAIAdvice}
                      disabled={loadingAI}
                      className="w-full mt-4 bg-indigo-600 hover:bg-indigo-500 disabled:bg-indigo-800 text-xs font-medium text-white py-2 px-3 rounded-lg flex items-center justify-center gap-2 transition-all cursor-pointer shadow-lg shadow-indigo-600/15"
                      id="regen-strategic-btn"
                    >
                      {loadingAI ? (
                        <RefreshCw className="h-3.5 w-3.5 animate-spin" />
                      ) : (
                        <Sparkles className="h-3.5 w-3.5" />
                      )}
                      {loadingAI ? "Consulting AI..." : "Request Strategic Action Plan"}
                    </button>
                  </div>
                </div>

                {/* SUBSCRIPTION DIALECTICS & SEGMENT DISTRIBUTION */}
                <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
                  {/* CHURN RATE BY SUBSCRIPTION TIER */}
                  <div className="bg-slate-900/80 border border-slate-900 rounded-xl p-5 shadow-lg flex flex-col lg:col-span-2 shadow-black/40">
                    <div className="flex items-center justify-between border-b border-slate-900 pb-3 mb-4">
                      <div className="flex items-center gap-2">
                        <CreditCard className="h-4 w-4 text-pink-400" />
                        <h3 className="text-xs font-semibold tracking-wider font-mono text-slate-300 uppercase">
                          Churn Rate by Subscription Tier
                        </h3>
                      </div>
                      <span className="text-[10px] px-2 py-0.5 bg-slate-950 border border-slate-800 text-slate-400 rounded-full font-mono">
                        Tier Pricing Impact
                      </span>
                    </div>

                    <p className="text-xs text-slate-400 leading-relaxed mb-4">
                      Comparing how billing packages and monthly costs impact user attrition. High-tier premium plans are often evaluated against delivered content value.
                    </p>

                    <div className="h-[200px] w-full">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart
                          data={tierStats}
                          margin={{ top: 10, right: 10, left: -20, bottom: 5 }}
                        >
                          <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                          <XAxis
                            dataKey="tier"
                            stroke="#64748b"
                            fontSize={10}
                            tickLine={false}
                          />
                          <YAxis 
                            stroke="#64748b" 
                            fontSize={10} 
                            tickLine={false} 
                            unit="%"
                          />
                          <RechartsTooltip
                            contentStyle={{
                              backgroundColor: "#141416",
                              borderColor: "#1F1F22",
                              borderRadius: "8px"
                            }}
                            labelStyle={{ color: "#94a3b8", fontWeight: "bold", fontSize: 11 }}
                            itemStyle={{ color: "#fff", fontSize: 11 }}
                          />
                          <Bar dataKey="churnRate" name="Churn Rate (%)" fill="#6366f1" radius={[4, 4, 0, 0]}>
                            {tierStats.map((entry, index) => {
                              const colors = {
                                "Basic": "#4f46e5",    // Basic Indigo
                                "Standard": "#8b5cf6", // Standard Violet
                                "Premium": "#ec4899"   // Premium Pink / Magenta
                              };
                              return <Cell key={`cell-${index}`} fill={colors[entry.tier as keyof typeof colors] || "#4f46e5"} />;
                            })}
                          </Bar>
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </div>

                  {/* USER SEGMENTS DISTRIBUTION */}
                  <div className="bg-slate-900 border border-slate-900 rounded-xl p-5 shadow-lg flex flex-col justify-between shadow-black/40">
                    <div>
                      <div className="flex items-center justify-between border-b border-slate-900 pb-3 mb-4">
                        <div className="flex items-center gap-2">
                          <Activity className="h-4 w-4 text-emerald-400" />
                          <h3 className="text-xs font-semibold tracking-wider font-mono text-slate-300 uppercase">
                            User Engagement Segments
                          </h3>
                        </div>
                        <span className="text-[10px] px-2 py-0.5 bg-slate-950 border border-slate-800 text-slate-400 rounded-full font-mono">
                          Usage Frequency
                        </span>
                      </div>

                      <p className="text-xs text-slate-400 leading-relaxed mb-4">
                        Analyzing total measured cohort partitioned by hours streamed and recency of platform interaction.
                      </p>

                      <div className="space-y-4">
                        {engagementDistribution.map((item, idx) => {
                          const colors = {
                            "High Engagement": "from-emerald-500 to-teal-500 text-emerald-400 bg-emerald-950/20 border-emerald-500/20",
                            "Medium Engagement": "from-indigo-500 to-violet-500 text-indigo-400 bg-indigo-950/20 border-indigo-500/20",
                            "Low Engagement": "from-rose-500 to-red-500 text-rose-400 bg-rose-950/20 border-rose-500/20"
                          };
                          const colorClass = colors[item.segment as keyof typeof colors] || "from-slate-500 to-slate-700 text-slate-400 bg-slate-950 border-slate-800";
                          
                          return (
                            <div key={item.segment} className="space-y-1.5">
                              <div className="flex justify-between items-center text-xs">
                                <span className="font-medium text-slate-200">{item.segment}</span>
                                <div className="flex items-center gap-2">
                                  <span className="text-slate-400 font-mono text-[11px]">{item.usersCount} users</span>
                                  <span className={`text-[10px] px-1.5 py-0.5 rounded border ${colorClass.split(" ").slice(2).join(" ")} font-mono`}>
                                    {item.percentage}%
                                  </span>
                                </div>
                              </div>
                              <div className="w-full bg-slate-950 rounded-full h-2">
                                <div 
                                  className={`h-2 rounded-full bg-gradient-to-r ${colorClass.split(" ").slice(0, 2).join(" ")}`} 
                                  style={{ width: `${item.percentage}%` }}
                                />
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  </div>
                </div>

                {/* SCATTER PLOT AND DEVS ALERTS CO-ROW */}
                <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
                  {/* SCATTER GRAPH */}
                  <div className="bg-slate-900 border border-slate-900 rounded-xl p-5 shadow-lg lg:col-span-2">
                    <div className="flex items-center justify-between border-b border-slate-900 pb-3 mb-4">
                      <h3 className="text-xs font-semibold tracking-wider font-mono text-slate-300 uppercase">
                        Activity vs Engagement Distribution Matrix
                      </h3>
                      <div className="flex items-center gap-3 text-[10px] font-mono">
                        <span className="flex items-center gap-1.5 text-red-400">
                          <span className="h-1.5 w-1.5 rounded-full bg-red-500" /> Churned
                        </span>
                        <span className="flex items-center gap-1.5 text-emerald-400">
                          <span className="h-1.5 w-1.5 rounded-full bg-emerald-500" /> Retained
                        </span>
                      </div>
                    </div>

                    <div className="h-[250px]">
                      <ResponsiveContainer width="100%" height="100%">
                        <ScatterChart margin={{ top: 10, right: 10, bottom: 5, left: -20 }}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                          <XAxis
                            type="number"
                            dataKey="watchTime"
                            name="Watch Time"
                            unit="Hrs"
                            stroke="#64748b"
                            fontSize={10}
                            tickLine={false}
                          />
                          <YAxis
                            type="number"
                            dataKey="lastActive"
                            name="Last Activity"
                            unit="Days"
                            stroke="#64748b"
                            fontSize={10}
                            tickLine={false}
                          />
                          <RechartsTooltip
                            cursor={{ strokeDasharray: "3 3", stroke: "#475569" }}
                            content={({ active, payload }) => {
                              if (active && payload && payload.length) {
                                const data = payload[0].payload;
                                return (
                                  <div className="bg-slate-950 border border-slate-800 p-2 text-[10px] text-slate-300 rounded space-y-1 shadow">
                                    <p className="font-mono text-white text-xs">User ID: {data.userId}</p>
                                    <p>Watch Time: {data.watchTime} Hrs</p>
                                    <p>Last Activity: {data.lastActive} Days Ago</p>
                                    <p className="font-semibold">
                                      Status:{" "}
                                      <span className={data.churn === 1 ? "text-red-400" : "text-emerald-400"}>
                                        {data.churn === 1 ? "Churned" : "Retained"}
                                      </span>
                                    </p>
                                  </div>
                                );
                              }
                              return null;
                            }}
                          />
                          <Scatter name="Users" data={scatterData}>
                            {scatterData.map((entry, index) => (
                              <Cell
                                key={`cell-${index}`}
                                fill={entry.churn === 1 ? "#ef4444" : "#10b981"}
                                fillOpacity={0.65}
                                r={entry.churn === 1 ? 5 : 4.5}
                              />
                            ))}
                          </Scatter>
                        </ScatterChart>
                      </ResponsiveContainer>
                    </div>
                  </div>

                  {/* COHORTS ALERTS FOR DEV */}
                  <div className="bg-slate-900 border border-slate-900 rounded-xl p-5 shadow-lg flex flex-col justify-between">
                    <div>
                      <div className="flex items-center gap-2 border-b border-slate-900 pb-3 mb-4">
                        <AlertTriangle className="h-4 w-4 text-amber-400" />
                        <h3 className="text-xs font-semibold tracking-wider font-mono text-slate-300 uppercase">
                          Stability Critical Alerts
                        </h3>
                      </div>

                      <div className="space-y-4">
                        {/* Alert conditional block (from requirements) */}
                        {appCrashAlertCount > 5 ? (
                          <div className="bg-red-500/10 border border-red-500/20 text-red-400 rounded-xl p-4 flex flex-col gap-3 relative overflow-hidden group">
                            <div className="absolute top-0 right-0 h-1.5 w-1.5 rounded-full bg-red-400 animate-ping m-3" />
                            <div className="flex items-start gap-2.5">
                              <AlertTriangle className="h-5 w-5 text-red-400 shrink-0 mt-0.5" />
                              <div>
                                <h4 className="text-xs font-bold text-white uppercase">Critical Infrastructure Hotspot</h4>
                                <p className="text-[11px] text-slate-350 leading-relaxed mt-1">
                                  Alert: <span className="font-bold underline text-red-300">{appCrashAlertCount} users</span> left recently due to "App Crashes". Developer intervention required.
                                </p>
                              </div>
                            </div>
                            <div className="text-[10px] font-mono text-slate-500 bg-slate-950/40 p-2 rounded border border-slate-900 leading-normal">
                              Diagnostic ID: CRASH_SW_V8<br />
                              Suggested fix: High latency detected in the HLS buffer loops for LG/Samsung smart application modules.
                            </div>
                          </div>
                        ) : (
                          <div className="bg-emerald-500/10 border border-emerald-500/20 text-emerald-400 rounded-xl p-4 flex items-center gap-3">
                            <CheckCircle className="h-5 w-5 text-emerald-400 shrink-0" />
                            <div>
                              <h4 className="text-xs font-bold text-white uppercase">Platform Health Normal</h4>
                              <p className="text-[11px] text-emerald-300 leading-normal mt-0.5">
                                Platform stability is currently within normal parameters. App Crashes represent minimal unsubscriptions.
                              </p>
                            </div>
                          </div>
                        )}

                        {/* Secondary retention warning warnings */}
                        <div className="bg-slate-950/50 border border-slate-900 rounded-xl p-4 flex flex-col gap-2">
                          <span className="text-[10px] font-bold tracking-wider font-mono text-slate-400 uppercase">
                            Operational Health Check
                          </span>
                          <div className="space-y-1.5 text-[11px] text-slate-300 font-mono">
                            <div className="flex justify-between items-center bg-slate-950 px-2 py-1 rounded">
                              <span>Risk Retained Subscribers:</span>
                              <span className="text-amber-400 font-bold">{stats.riskCount}</span>
                            </div>
                            <div className="flex justify-between items-center bg-slate-950 px-2 py-1 rounded">
                              <span>Mean Support Tickets:</span>
                              <span className="text-slate-200">
                                {(users.reduce((acc, u) => acc + u.Support_Tickets, 0) / (users.length || 1)).toFixed(1)}
                              </span>
                            </div>
                          </div>
                        </div>
                      </div>
                    </div>

                    <button
                      onClick={() => setActiveTab("analysis")}
                      className="w-full mt-4 py-2 hover:bg-slate-800 text-xs text-indigo-400 hover:text-indigo-300 border border-slate-800/80 rounded-lg font-mono text-center transition-all cursor-pointer"
                    >
                      Diagnose High-Risk Subscribers &rarr;
                    </button>
                  </div>
                </div>
              </motion.div>
            )}

            {/* ====== DETAILED BEHAVIOR ANALYSIS TAB ====== */}
            {activeTab === "analysis" && (
              <motion.div
                initial={{ opacity: 0, y: 8 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -8 }}
                transition={{ duration: 0.15 }}
                className="grid grid-cols-1 lg:grid-cols-3 gap-6"
                key="behavior-analysis-view"
              >
                {/* FILTERS PANEL AND DATA LIST (LEFT SUBCOL) */}
                <div className="lg:col-span-2 flex flex-col gap-4">
                  {/* SEARCH FILTERS BADGE DRAWER */}
                  <div className="bg-slate-900 border border-slate-900 rounded-xl p-4 shadow shadow-black/40 flex flex-col md:flex-row gap-3 items-center justify-between">
                    <div className="relative w-full md:w-56">
                      <Search className="absolute left-2.5 top-2.5 h-3.5 w-3.5 text-slate-500" />
                      <input
                        type="text"
                        placeholder="Search User ID..."
                        value={searchQuery}
                        onChange={e => setSearchQuery(e.target.value)}
                        className="w-full bg-slate-950 pl-8 pr-3 py-2 text-xs text-white placeholder-slate-500 border border-slate-800 focus:border-indigo-500 rounded-lg outline-none"
                      />
                    </div>

                    <div className="flex flex-wrap items-center gap-3 w-full md:w-auto">
                      <div className="flex items-center gap-1.5">
                        <Filter className="h-3.5 w-3.5 text-slate-500" />
                        <select
                          value={filterChurn}
                          onChange={e => setFilterChurn(e.target.value)}
                          className="bg-slate-950 text-[11px] text-slate-300 border border-slate-800 px-2 py-1.5 rounded outline-none focus:border-indigo-500 animate-none"
                        >
                          <option value="All">All Statuses</option>
                          <option value="Churned">Churned</option>
                          <option value="Retained">Retained</option>
                        </select>
                      </div>

                      <select
                        value={filterDevice}
                        onChange={e => setFilterDevice(e.target.value)}
                        className="bg-slate-950 text-[11px] text-slate-300 border border-slate-800 px-2 py-1.5 rounded outline-none focus:border-indigo-500"
                      >
                        <option value="All">All Devices</option>
                        <option value="Mobile">Mobile</option>
                        <option value="Smart TV">Smart TV</option>
                        <option value="Tablet">Tablet</option>
                        <option value="Laptop">Laptop</option>
                      </select>

                      <select
                        value={filterGenre}
                        onChange={e => setFilterGenre(e.target.value)}
                        className="bg-slate-950 text-[11px] text-slate-300 border border-slate-800 px-2 py-1.5 rounded outline-none"
                      >
                        <option value="All">All Genres</option>
                        <option value="Sci-Fi">Sci-Fi</option>
                        <option value="Comedy">Comedy</option>
                        <option value="Drama">Drama</option>
                        <option value="Action">Action</option>
                        <option value="Horror">Horror</option>
                      </select>

                      <select
                        value={filterTier}
                        onChange={e => setFilterTier(e.target.value)}
                        className="bg-slate-950 text-[11px] text-slate-300 border border-slate-800 px-2 py-1.5 rounded outline-none focus:border-indigo-500"
                      >
                        <option value="All">All Tiers</option>
                        <option value="Basic">Basic Tier</option>
                        <option value="Standard">Standard Tier</option>
                        <option value="Premium">Premium Tier</option>
                      </select>

                      <select
                        value={filterSegment}
                        onChange={e => setFilterSegment(e.target.value)}
                        className="bg-slate-950 text-[11px] text-slate-300 border border-slate-800 px-2 py-1.5 rounded outline-none focus:border-indigo-500"
                      >
                        <option value="All">All Segments</option>
                        <option value="High Engagement">High Engagement</option>
                        <option value="Medium Engagement">Medium Engagement</option>
                        <option value="Low Engagement">Low Engagement</option>
                      </select>
                    </div>
                  </div>

                  {/* USER DATA GRID TABLE */}
                  <div className="bg-slate-900 border border-slate-900 rounded-xl overflow-hidden shadow-lg flex flex-col">
                    <div className="border-b border-slate-950/60 px-5 py-3 bg-slate-900 flex justify-between items-center">
                      <span className="text-[10px] tracking-wider font-mono font-bold text-slate-450 uppercase">
                        Matched Accounts ({filteredUsers.length})
                      </span>
                      <span className="text-[9px] font-mono text-slate-500">
                        Select any user to inspect and run strategic AI plans
                      </span>
                    </div>

                    <div className="overflow-x-auto overflow-y-auto max-h-[460px] scrollbar-thin">
                      <table className="w-full text-left border-collapse">
                        <thead>
                          <tr className="bg-slate-950 border-b border-slate-900 text-[10px] font-mono text-slate-450 tracking-wider">
                            <th className="p-3">User ID</th>
                            <th className="p-3">Tier</th>
                            <th className="p-3">Engagement</th>
                            <th className="p-3">Watch Time</th>
                            <th className="p-3">Cost</th>
                            <th className="p-3">Tickets</th>
                            <th className="p-3">Age</th>
                            <th className="p-3">Genre</th>
                            <th className="p-3">Last Active</th>
                            <th className="p-3">Churn Status</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-900 text-xs">
                          {filteredUsers.length === 0 ? (
                            <tr>
                              <td colSpan={10} className="p-12 text-center text-slate-500 font-mono">
                                No subscriber records match active filters.
                              </td>
                            </tr>
                          ) : (
                            filteredUsers.map(u => {
                              const isSelected = selectedUser?.User_ID === u.User_ID;
                              return (
                                <tr
                                  key={u.User_ID}
                                  onClick={() => {
                                    setSelectedUser(u);
                                    setSelectedUserInsight("");
                                  }}
                                  className={`hover:bg-slate-800/40 cursor-pointer transition-colors ${
                                    isSelected ? "bg-indigo-650/15 border-l-2 border-indigo-500" : ""
                                  }`}
                                >
                                  <td className="p-3 font-mono font-medium text-white">#{u.User_ID}</td>
                                  <td className="p-3">
                                    <span className={`px-1.5 py-0.5 rounded text-[10px] uppercase font-bold border ${
                                      u.Subscription_Tier === "Premium" ? "bg-pink-500/10 text-pink-450 border-pink-500/20" :
                                      u.Subscription_Tier === "Standard" ? "bg-violet-500/10 text-violet-450 border-violet-500/20" :
                                      "bg-indigo-500/10 text-indigo-400 border-indigo-500/20"
                                    }`}>
                                      {u.Subscription_Tier}
                                    </span>
                                  </td>
                                  <td className="p-3">
                                    <span className={`px-1.5 py-0.5 rounded text-[10px] ${
                                      getUserSegment(u) === "High Engagement" ? "text-emerald-400 bg-emerald-950/30 font-semibold" :
                                      getUserSegment(u) === "Low Engagement" ? "text-rose-400 bg-rose-950/30 font-semibold" :
                                      "text-slate-300 bg-slate-950/40"
                                    }`}>
                                      {getUserSegment(u)}
                                    </span>
                                  </td>
                                  <td className="p-3 text-slate-300">{u.Watch_Time_Hrs} Hrs</td>
                                  <td className="p-3 text-slate-350">${u.Monthly_Cost}</td>
                                  <td className="p-3">
                                    <span
                                      className={`px-1.5 py-0.5 rounded text-[10px] font-mono ${
                                        u.Support_Tickets >= 5
                                          ? "bg-red-500/10 text-red-400"
                                          : "bg-slate-950 text-slate-400"
                                      }`}
                                    >
                                      {u.Support_Tickets} Tkt
                                    </span>
                                  </td>
                                  <td className="p-3 text-slate-400">{u.Age}</td>
                                  <td className="p-3 text-slate-400">{u.Preferred_Genre}</td>
                                  <td className="p-3 text-slate-300 font-mono text-[11px]">
                                    {u.Last_Activity_Days_Ago}d ago
                                  </td>
                                  <td className="p-3">
                                    <span
                                      className={`px-2 py-0.5 rounded-full text-[9px] font-mono leading-none border inline-block ${
                                        u.Churn === 1
                                          ? "bg-red-500/10 text-red-400 border-red-500/20"
                                          : "bg-emerald-500/10 text-emerald-400 border-emerald-500/20"
                                      }`}
                                    >
                                      {u.Churn === 1 ? "Left" : "Retained"}
                                    </span>
                                  </td>
                                </tr>
                              );
                            })
                          )}
                        </tbody>
                      </table>
                    </div>
                  </div>
                </div>

                {/* USER INSPECTOR & ACTION DETECTOR PANEL (RIGHT SUBCOL) */}
                <div className="lg:col-span-1">
                  <div className="bg-slate-900 border border-slate-900 rounded-xl p-5 shadow-lg relative min-h-[500px]">
                    {selectedUser ? (
                      <div className="space-y-5">
                        <div className="flex justify-between items-start border-b border-slate-950 pb-3">
                          <div>
                            <div className="flex items-center gap-1.5">
                              <User className="h-4 w-4 text-indigo-400" />
                              <h3 className="font-display font-bold text-white">Subscriber #{selectedUser.User_ID}</h3>
                            </div>
                            <span className="text-[10px] font-mono text-slate-400">
                              {selectedUser.Age} Yrs • {selectedUser.Device_Type} client
                            </span>
                          </div>
                          <span
                            className={`px-2 py-0.5 rounded shadow text-[9px] font-mono border ${
                              selectedUser.Churn === 1
                                ? "bg-red-500/10 text-red-400 border-red-400/20"
                                : "bg-emerald-505/10 text-emerald-400 border-emerald-400/20"
                            }`}
                          >
                            {selectedUser.Churn === 1 ? "CHURNED" : "RETAINED"}
                          </span>
                        </div>

                        {/* METRIC SPECS GRID */}
                        <div className="grid grid-cols-2 gap-3">
                          <div className="bg-slate-950 p-2.5 rounded-lg border border-slate-900/60">
                            <span className="text-[9px] text-slate-500 uppercase font-mono">Watch Volume</span>
                            <div className="flex items-center gap-1.5 mt-1 font-semibold text-xs text-white">
                              <Clock className="h-3.5 w-3.5 text-indigo-400" />
                              {selectedUser.Watch_Time_Hrs} Hrs
                            </div>
                          </div>

                          <div className="bg-slate-950 p-2.5 rounded-lg border border-slate-900/60">
                            <span className="text-[9px] text-slate-500 uppercase font-mono">Monthly Rate</span>
                            <div className="flex items-center gap-1.5 mt-1 font-semibold text-xs text-white">
                              <CreditCard className="h-3.5 w-3.5 text-indigo-400" />
                              ${selectedUser.Monthly_Cost}/mo
                            </div>
                          </div>

                          <div className="bg-slate-950 p-2.5 rounded-lg border border-slate-900/60">
                            <span className="text-[9px] text-slate-500 uppercase font-mono">Active Support</span>
                            <div className="flex items-center gap-1.5 mt-1 font-semibold text-xs text-white">
                              <AlertTriangle className="h-3.5 w-3.5 text-amber-500" />
                              {selectedUser.Support_Tickets} Tickets
                            </div>
                          </div>

                          <div className="bg-slate-950 p-2.5 rounded-lg border border-slate-900/60">
                            <span className="text-[9px] text-slate-500 uppercase font-mono">Last Activity</span>
                            <div className="flex items-center gap-1.5 mt-1 font-semibold text-xs text-white">
                              <Activity className="h-3.5 w-3.5 text-indigo-400" />
                              {selectedUser.Last_Activity_Days_Ago} Days Ago
                            </div>
                          </div>

                          <div className="bg-slate-950 p-2.5 rounded-lg border border-slate-900/60">
                            <span className="text-[9px] text-slate-500 uppercase font-mono">Subscription Tier</span>
                            <div className="flex items-center gap-1.5 mt-1 font-semibold text-xs text-white">
                              <CreditCard className="h-3.5 w-3.5 text-pink-400" />
                              {selectedUser.Subscription_Tier}
                            </div>
                          </div>

                          <div className="bg-slate-950 p-2.5 rounded-lg border border-slate-900/60">
                            <span className="text-[9px] text-slate-500 uppercase font-mono">User Segment</span>
                            <div className="flex items-center gap-1.5 mt-1 font-semibold text-[11px] text-white">
                              <Activity className="h-3.5 w-3.5 text-emerald-400" />
                              {getUserSegment(selectedUser)}
                            </div>
                          </div>
                        </div>

                        {/* Model-Based Churn Risk Analysis (Predict on selected user!) */}
                        <div className="bg-slate-950 p-3 rounded-lg border border-slate-900/80">
                          <span className="text-[9px] font-bold tracking-wider font-mono text-slate-400 uppercase">
                            Model Churn Risk Assessment
                          </span>
                          <div className="space-y-2 mt-2">
                            {/* LR Predictive metric */}
                            <div className="flex justify-between text-xs font-mono">
                              <span className="text-slate-450 text-[10px]">Logistic Regression:</span>
                              {models.logisticRegression ? (
                                <span className="text-white font-medium">
                                  {(predictChurnProbability(selectedUser, "logisticRegression", models.logisticRegression) * 100).toFixed(0)}%
                                </span>
                              ) : (
                                <span className="text-slate-600">Untrained</span>
                              )}
                            </div>
                            {/* SVM Predictive metric */}
                            <div className="flex justify-between text-xs font-mono">
                              <span className="text-slate-450 text-[10px]">Support Vector (SVM):</span>
                              {models.svm ? (
                                <span className="text-white font-medium">
                                  {(predictChurnProbability(selectedUser, "svm", models.svm) * 100).toFixed(0)}%
                                </span>
                              ) : (
                                <span className="text-slate-600">Untrained</span>
                              )}
                            </div>
                            {/* GBDT Predictive metric */}
                            <div className="flex justify-between text-xs font-mono">
                              <span className="text-slate-450 text-[10px]">Gradient Boosting (GBDT):</span>
                              {models.gradientBoosting ? (
                                <span className={selectedUser.Churn === 1 ? "text-red-400 font-bold" : "text-emerald-400 font-bold"}>
                                  {(predictChurnProbability(selectedUser, "gradientBoosting", models.gradientBoosting) * 100).toFixed(0)}%
                                </span>
                              ) : (
                                <span className="text-slate-600">Untrained</span>
                              )}
                            </div>
                          </div>
                        </div>

                        {/* GEMINI PERSONALIZED RETENTION COPY */}
                        <div className="border-t border-slate-950 pt-4 space-y-3">
                          <div className="flex items-center justify-between">
                            <span className="text-[10px] font-bold tracking-wider font-mono text-indigo-400 uppercase flex items-center gap-1">
                              <Sparkles className="h-3.5 w-3.5" />
                              Custom AI Action Plan
                            </span>
                          </div>

                          <p className="text-[11px] text-slate-400 leading-normal">
                            Generate metrics-aware automated marketing, pricing compromises, or customer assistance blueprints specifically targeting User #{selectedUser.User_ID} to maximize retention.
                          </p>

                          {selectedUserInsight ? (
                            <div className="bg-slate-950 border border-slate-900 rounded-lg p-3 text-xs leading-relaxed text-slate-300 font-sans space-y-1 max-h-[190px] overflow-y-auto scrollbar-thin">
                              {selectedUserInsight.split("\n").map((line, idx) => {
                                if (line.startsWith("*") || line.startsWith("-")) {
                                  return (
                                    <div key={idx} className="flex gap-1.5 items-start">
                                      <span className="text-indigo-400 font-bold">•</span>
                                      <span>{line.replace(/^[\*\-]\s*(.*?)/, "$1")}</span>
                                    </div>
                                  );
                                }
                                return <p key={idx}>{line}</p>;
                              })}
                            </div>
                          ) : (
                            <button
                              onClick={() => requestPersonalRetentionAIAdvice(selectedUser)}
                              disabled={loadingSelectedUserAI}
                              className="w-full bg-slate-950 hover:bg-slate-800 disabled:bg-slate-950 text-[11px] font-mono text-indigo-400 hover:text-indigo-300 border border-indigo-400/20 hover:border-indigo-400/40 p-2.5 rounded-lg flex items-center justify-center gap-2 transition-all cursor-pointer"
                            >
                              {loadingSelectedUserAI ? (
                                <RefreshCw className="h-3 w-3 animate-spin text-indigo-400" />
                              ) : (
                                <Brain className="h-3.5 w-3.5" />
                              )}
                              {loadingSelectedUserAI ? "Structuring recovery plan..." : "Generate AI Recovery Blueprint"}
                            </button>
                          )}
                        </div>
                      </div>
                    ) : (
                      <div className="absolute inset-0 flex flex-col items-center justify-center p-6 text-center">
                        <Users className="h-10 w-10 text-slate-750 mb-3 animate-pulse" />
                        <h4 className="text-xs font-mono font-semibold text-slate-400 uppercase tracking-widest">
                          Subscriber Inspector
                        </h4>
                        <p className="text-[11px] text-slate-500 max-w-xs mt-2 leading-relaxed">
                          Click any active row in the user ledger grid to view custom behavioral metrics, multi-model predicted probabilities, and customized recovery copies generated by Gemini.
                        </p>
                      </div>
                    )}
                  </div>
                </div>
              </motion.div>
            )}

            {/* ====== AI MODEL TRAINING STUDIO ====== */}
            {activeTab === "prediction" && (
              <motion.div
                initial={{ opacity: 0, y: 8 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -8 }}
                transition={{ duration: 0.15 }}
                className="flex flex-col gap-6"
                key="ai-predict-view"
              >
                {/* STUDIO CONFIGURATION & RUN DRAWER */}
                <div className="grid grid-cols-1 lg:grid-cols-4 gap-6">
                  {/* CONFIG CONTROLS PANEL */}
                  <div className="bg-slate-900 border border-slate-900 rounded-xl p-5 shadow-lg space-y-5 lg:col-span-1">
                    <div className="border-b border-slate-950 pb-3 flex items-center justify-between">
                      <div className="flex items-center gap-2">
                        <Sliders className="h-4 w-4 text-indigo-400" />
                        <h3 className="text-xs font-semibold tracking-wider font-mono text-slate-300 uppercase">
                          Hyperparameter Studio
                        </h3>
                      </div>
                    </div>

                    {/* MODEL SELECTORS */}
                    <div className="space-y-4 max-h-[400px] overflow-y-auto pr-1 sm:max-h-none scrollbar-thin">
                      {/* LR section */}
                      <div className="bg-slate-950 p-3 rounded-lg border border-slate-900/60 space-y-3">
                        <span className="text-[10px] font-bold font-mono text-indigo-405 tracking-wide uppercase">
                          Logistic Regression
                        </span>
                        <div className="space-y-2">
                          <div>
                            <div className="flex justify-between text-[10px] text-slate-400 font-mono">
                              <span>Learning Rate ({lrRate})</span>
                            </div>
                            <input
                              type="range"
                              min="0.01"
                              max="0.30"
                              step="0.01"
                              value={lrRate}
                              onChange={e => setLrRate(Number(e.target.value))}
                              className="w-full h-1 bg-slate-900 rounded-lg appearance-none cursor-pointer accent-indigo-505"
                            />
                          </div>
                          <div>
                            <div className="flex justify-between text-[10px] text-slate-400 font-mono">
                              <span>Max Epochs ({lrEpochs})</span>
                            </div>
                            <input
                              type="range"
                              min="50"
                              max="500"
                              step="25"
                              value={lrEpochs}
                              onChange={e => setLrEpochs(Number(e.target.value))}
                              className="w-full h-1 bg-slate-900 rounded-lg appearance-none cursor-pointer accent-indigo-505"
                            />
                          </div>
                          <div>
                            <div className="flex justify-between text-[10px] text-slate-400 font-mono">
                              <span>L2 penalty ({lrL2})</span>
                            </div>
                            <input
                              type="range"
                              min="0.00"
                              max="0.10"
                              step="0.01"
                              value={lrL2}
                              onChange={e => setLrL2(Number(e.target.value))}
                              className="w-full h-1 bg-slate-900 rounded-lg appearance-none cursor-pointer accent-indigo-505"
                            />
                          </div>
                        </div>
                      </div>

                      {/* SVM section */}
                      <div className="bg-slate-950 p-3 rounded-lg border border-slate-900/60 space-y-3">
                        <span className="text-[10px] font-bold font-mono text-indigo-405 tracking-wide uppercase">
                          Support Vector (SVM)
                        </span>
                        <div className="space-y-2">
                          <div>
                            <div className="flex justify-between text-[10px] text-slate-400 font-mono">
                              <span>Loss Learning ({svmRate})</span>
                            </div>
                            <input
                              type="range"
                              min="0.005"
                              max="0.1"
                              step="0.005"
                              value={svmRate}
                              onChange={e => setSvmRate(Number(e.target.value))}
                              className="w-full h-1 bg-slate-900 rounded-lg appearance-none cursor-pointer accent-indigo-505"
                            />
                          </div>
                          <div>
                            <div className="flex justify-between text-[10px] text-slate-400 font-mono">
                              <span>Regularizer C ({svmC})</span>
                            </div>
                            <input
                              type="range"
                              min="0.1"
                              max="5.0"
                              step="0.1"
                              value={svmC}
                              onChange={e => setSvmC(Number(e.target.value))}
                              className="w-full h-1 bg-slate-900 rounded-lg appearance-none cursor-pointer accent-indigo-505"
                            />
                          </div>
                          <div>
                            <div className="flex justify-between text-[10px] text-slate-400 font-mono">
                              <span>Epochs ({svmEpochs})</span>
                            </div>
                            <input
                              type="range"
                              min="50"
                              max="400"
                              step="25"
                              value={svmEpochs}
                              onChange={e => setSvmEpochs(Number(e.target.value))}
                              className="w-full h-1 bg-slate-900 rounded-lg appearance-none cursor-pointer accent-indigo-505"
                            />
                          </div>
                        </div>
                      </div>

                      {/* GBDT section */}
                      <div className="bg-slate-950 p-3 rounded-lg border border-slate-900/60 space-y-3">
                        <span className="text-[10px] font-bold font-mono text-indigo-455 tracking-wide uppercase">
                          Gradient Boosting (GBDT)
                        </span>
                        <div className="space-y-2">
                          <div>
                            <div className="flex justify-between text-[10px] text-slate-400 font-mono">
                              <span>Boost Steps M ({gbTrees})</span>
                            </div>
                            <input
                              type="range"
                              min="5"
                              max="50"
                              step="1"
                              value={gbTrees}
                              onChange={e => setGbTrees(Number(e.target.value))}
                              className="w-full h-1 bg-slate-900 rounded-lg appearance-none cursor-pointer accent-indigo-550"
                            />
                          </div>
                          <div>
                            <div className="flex justify-between text-[10px] text-slate-400 font-mono">
                              <span>Tree Shrinkage ({gbRate})</span>
                            </div>
                            <input
                              type="range"
                              min="0.05"
                              max="0.4"
                              step="0.05"
                              value={gbRate}
                              onChange={e => setGbRate(Number(e.target.value))}
                              className="w-full h-1 bg-slate-900 rounded-lg appearance-none cursor-pointer accent-indigo-550"
                            />
                          </div>
                          <div>
                            <div className="flex justify-between text-[10px] text-slate-400 font-mono">
                              <span>Stump Max Depth ({gbDepth})</span>
                            </div>
                            <input
                              type="range"
                              min="1"
                              max="5"
                              step="1"
                              value={gbDepth}
                              onChange={e => setGbDepth(Number(e.target.value))}
                              className="w-full h-1 bg-slate-900 rounded-lg appearance-none cursor-pointer accent-indigo-550"
                            />
                          </div>
                        </div>
                      </div>
                    </div>

                    <button
                      onClick={executeTrainSequence}
                      disabled={isTraining}
                      className="w-full bg-indigo-600 hover:bg-indigo-500 disabled:bg-indigo-750 text-xs font-semibold py-3 px-4 rounded-xl flex items-center justify-center gap-2 transition-all cursor-pointer shadow-lg shadow-indigo-600/10"
                      id="train-btn"
                    >
                      {isTraining ? (
                        <RefreshCw className="h-4 w-4 animate-spin" />
                      ) : (
                        <Play className="h-4 w-4 fill-white" />
                      )}
                      {isTraining ? "Fitting Models..." : "Fit Model Ensemble"}
                    </button>
                  </div>

                  {/* TRAINED MODEL METRICS TABLES */}
                  <div className="bg-slate-900 border border-slate-900 rounded-xl p-5 shadow-lg lg:col-span-3 flex flex-col justify-between">
                    <div>
                      <div className="border-b border-slate-950/60 pb-3 mb-4 flex flex-col md:flex-row justify-between md:items-center gap-3">
                        <div className="flex flex-col">
                          <span className="text-xs font-bold font-mono tracking-wider text-slate-300 uppercase">
                            Algorithm Leaderboard (Validation Metrics)
                          </span>
                          <span className="text-[10px] font-mono text-slate-500 mt-0.5">
                            Holdout evaluation pool: 30% synthetic data (shuffle seeded)
                          </span>
                        </div>
                        
                        <div className="flex items-center gap-2">
                          <select
                            value={selectedLeaderboardModel}
                            onChange={e => setSelectedLeaderboardModel(e.target.value as any)}
                            className="bg-slate-950 text-[11px] text-slate-300 border border-slate-800 px-2.5 py-1.5 rounded-lg outline-none focus:border-indigo-500 font-mono cursor-pointer"
                          >
                            <option value="logisticRegression">Logistic Regression</option>
                            <option value="svm">Linear SVM</option>
                            <option value="gradientBoosting">Gradient Boosting</option>
                          </select>
                          
                          <button
                            onClick={exportModelConfig}
                            disabled={!models[selectedLeaderboardModel]}
                            className="bg-indigo-600 hover:bg-indigo-500 disabled:bg-slate-800 disabled:text-slate-500 disabled:border-slate-850 border border-indigo-500/10 text-[11px] font-mono font-medium text-white px-3 py-1.5 rounded-lg flex items-center gap-1.5 transition-all cursor-pointer shadow-md shadow-indigo-600/5 disabled:shadow-none"
                            id="export-config-btn"
                          >
                            <Download className="h-3.5 w-3.5" />
                            <span>Export Model Config</span>
                          </button>
                        </div>
                      </div>

                      {/* 3 models comparative block */}
                      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                        {/* LR CARD */}
                        <div className="bg-slate-950 p-4 rounded-xl border border-slate-900 flex flex-col justify-between min-h-[170px]">
                          <div>
                            <div className="flex justify-between items-center mb-2">
                              <span className="text-xs font-semibold font-mono text-white">Logistic Regression</span>
                              <span className="text-[9px] font-mono text-slate-500">GD + L2</span>
                            </div>
                            {models.logisticRegression ? (
                              <div className="space-y-1.5 font-mono text-[11px] text-slate-300">
                                <div className="flex justify-between">
                                  <span className="text-slate-500">Accuracy:</span>
                                  <span className="text-white font-medium">{(models.logisticRegression.accuracy * 100).toFixed(1)}%</span>
                                </div>
                                <div className="flex justify-between">
                                  <span className="text-slate-500">Precision:</span>
                                  <span>{(models.logisticRegression.precision * 100).toFixed(1)}%</span>
                                </div>
                                <div className="flex justify-between">
                                  <span className="text-slate-500">Recall:</span>
                                  <span>{(models.logisticRegression.recall * 100).toFixed(1)}%</span>
                                </div>
                                <div className="flex justify-between">
                                  <span className="text-slate-500">F1 Score:</span>
                                  <span className="text-indigo-400 font-bold">{(models.logisticRegression.f1Score * 100).toFixed(1)}%</span>
                                </div>
                              </div>
                            ) : (
                              <p className="text-slate-600 text-xs py-4 font-mono">Not trained.</p>
                            )}
                          </div>
                          {models.logisticRegression && (
                            <span className="text-[9px] font-mono text-slate-500 mt-2 border-t border-slate-900 pt-2 block">
                              Fit Duration: {models.logisticRegression.trainingTimeMs.toFixed(1)} ms
                            </span>
                          )}
                        </div>

                        {/* SVM CARD */}
                        <div className="bg-slate-950 p-4 rounded-xl border border-slate-900 flex flex-col justify-between min-h-[170px]">
                          <div>
                            <div className="flex justify-between items-center mb-2">
                              <span className="text-xs font-semibold font-mono text-white">Linear SVM</span>
                              <span className="text-[9px] font-mono text-slate-500">Margin Hinge</span>
                            </div>
                            {models.svm ? (
                              <div className="space-y-1.5 font-mono text-[11px] text-slate-300">
                                <div className="flex justify-between">
                                  <span className="text-slate-500">Accuracy:</span>
                                  <span className="text-white font-medium">{(models.svm.accuracy * 100).toFixed(1)}%</span>
                                </div>
                                <div className="flex justify-between">
                                  <span className="text-slate-500">Precision:</span>
                                  <span>{(models.svm.precision * 100).toFixed(1)}%</span>
                                </div>
                                <div className="flex justify-between">
                                  <span className="text-slate-500">Recall:</span>
                                  <span>{(models.svm.recall * 100).toFixed(1)}%</span>
                                </div>
                                <div className="flex justify-between">
                                  <span className="text-slate-500">F1 Score:</span>
                                  <span className="text-indigo-400 font-bold">{(models.svm.f1Score * 100).toFixed(1)}%</span>
                                </div>
                              </div>
                            ) : (
                              <p className="text-slate-600 text-xs py-4 font-mono">Not trained.</p>
                            )}
                          </div>
                          {models.svm && (
                            <span className="text-[9px] font-mono text-slate-500 mt-2 border-t border-slate-900 pt-2 block">
                              Fit Duration: {models.svm.trainingTimeMs.toFixed(1)} ms
                            </span>
                          )}
                        </div>

                        {/* GBDT CARD */}
                        <div className="bg-slate-950 p-4 rounded-xl border border-slate-900 flex flex-col justify-between min-h-[170px]">
                          <div>
                            <div className="flex justify-between items-center mb-2">
                              <span className="text-xs font-semibold font-mono text-indigo-400">Gradient Boosting</span>
                              <span className="text-[9px] font-mono text-indigo-500">Decision Trees</span>
                            </div>
                            {models.gradientBoosting ? (
                              <div className="space-y-1.5 font-mono text-[11px] text-slate-300">
                                <div className="flex justify-between">
                                  <span className="text-slate-500">Accuracy:</span>
                                  <span className="text-white font-medium">{(models.gradientBoosting.accuracy * 100).toFixed(1)}%</span>
                                </div>
                                <div className="flex justify-between">
                                  <span className="text-slate-500">Precision:</span>
                                  <span>{(models.gradientBoosting.precision * 100).toFixed(1)}%</span>
                                </div>
                                <div className="flex justify-between">
                                  <span className="text-slate-500">Recall:</span>
                                  <span>{(models.gradientBoosting.recall * 100).toFixed(1)}%</span>
                                </div>
                                <div className="flex justify-between">
                                  <span className="text-slate-500">F1 Score:</span>
                                  <span className="text-indigo-455 font-bold">{(models.gradientBoosting.f1Score * 100).toFixed(1)}%</span>
                                </div>
                              </div>
                            ) : (
                              <p className="text-slate-600 text-xs py-4 font-mono">Not trained.</p>
                            )}
                          </div>
                          {models.gradientBoosting && (
                            <span className="text-[9px] font-mono text-slate-500 mt-2 border-t border-slate-900 pt-2 block">
                              Fit Duration: {models.gradientBoosting.trainingTimeMs.toFixed(1)} ms
                            </span>
                          )}
                        </div>
                      </div>
                    </div>

                    {/* CONVERGENCE PROGRESS PLOT */}
                    <div className="mt-6 border-t border-slate-950 pt-5">
                      <span className="text-[10px] font-bold font-mono text-slate-450 tracking-wider uppercase block mb-3">
                        Model Training Convergence Loop (Log Loss vs Epoch)
                      </span>
                      <div className="h-[140px]">
                        {models.logisticRegression && models.gradientBoosting && (
                          <ResponsiveContainer width="100%" height="100%">
                            <LineChart margin={{ top: 5, right: 10, left: -25, bottom: 5 }}>
                              <CartesianGrid strokeDasharray="3 3" stroke="#161e2e" />
                              <XAxis dataKey="epoch" stroke="#475569" fontSize={9} tickLine={false} />
                              <YAxis stroke="#475569" fontSize={9} tickLine={false} />
                              <RechartsTooltip
                                contentStyle={{
                                  backgroundColor: "#141416",
                                  borderColor: "#1F1F22",
                                  borderRadius: "6px"
                                }}
                                labelStyle={{ color: "#94a3b8", fontSize: 10 }}
                                itemStyle={{ color: "#fff", fontSize: 10 }}
                              />
                              <Line
                                name="Logistic Loss"
                                type="monotone"
                                data={models.logisticRegression.lossHistory}
                                dataKey="loss"
                                stroke="#4f46e5"
                                strokeWidth={1.5}
                                dot={false}
                              />
                              <Line
                                name="SVM Margin Hinge"
                                type="monotone"
                                data={models.svm?.lossHistory || []}
                                dataKey="loss"
                                stroke="#ec4899"
                                strokeWidth={1.5}
                                dot={false}
                              />
                              {models.gradientBoosting && (
                                <Line
                                  name="Boosting Residual Loss"
                                  type="monotone"
                                  data={models.gradientBoosting.lossHistory}
                                  dataKey="loss"
                                  stroke="#a855f7"
                                  strokeWidth={1.5}
                                  dot={false}
                                />
                              )}
                              <Legend verticalAlign="top" height={24} iconSize={10} style={{ fontSize: 9 }} />
                            </LineChart>
                          </ResponsiveContainer>
                        )}
                      </div>
                    </div>
                  </div>
                </div>

                {/* CONFUSION MATRIX AND FEATURE IMPORTANCES */}
                <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
                  {/* CONFUSION MATRICES PANEL */}
                  <div className="bg-slate-900 border border-slate-900 rounded-xl p-5 shadow-lg flex flex-col justify-between">
                    <div>
                      <div className="border-b border-slate-950 pb-3 mb-4">
                        <h3 className="text-xs font-semibold tracking-wider font-mono text-slate-300 uppercase">
                          Validation Confusion Matrices
                        </h3>
                      </div>

                      <div className="space-y-4">
                        {models.gradientBoosting ? (
                          <div className="space-y-3">
                            <span className="text-[10px] font-mono text-indigo-400 block uppercase">
                              Gradient Boosting CART Ensemble Matrix:
                            </span>
                            <div className="grid grid-cols-2 gap-2 text-center text-xs font-mono">
                              <div className="bg-slate-950 p-2.5 rounded border border-slate-900 flex flex-col justify-center">
                                <span className="text-[9px] text-slate-550 block">True Negatives (TN)</span>
                                <span className="text-white font-bold text-sm mt-1">
                                  {models.gradientBoosting.confusionMatrix.tn}
                                </span>
                                <span className="text-[8px] text-slate-600">Correct Retained</span>
                              </div>
                              <div className="bg-slate-950 p-2.5 rounded border border-slate-900/60 flex flex-col justify-center">
                                <span className="text-[9px] text-red-500/80 block">False Positives (FP)</span>
                                <span className="text-red-400 font-bold text-sm mt-1">
                                  {models.gradientBoosting.confusionMatrix.fp}
                                </span>
                                <span className="text-[8px] text-slate-600">Incorrect Churn</span>
                              </div>
                              <div className="bg-slate-950 p-2.5 rounded border border-slate-900/60 flex flex-col justify-center">
                                <span className="text-[9px] text-amber-500/80 block">False Negatives (FN)</span>
                                <span className="text-amber-405 font-bold text-sm mt-1">
                                  {models.gradientBoosting.confusionMatrix.fn}
                                </span>
                                <span className="text-[8px] text-slate-600">Missed Churn</span>
                              </div>
                              <div className="bg-slate-950 p-2.5 rounded border border-slate-900 flex flex-col justify-center">
                                <span className="text-[9px] text-emerald-500/80 block">True Positives (TP)</span>
                                <span className="text-emerald-400 font-bold text-sm mt-1">
                                  {models.gradientBoosting.confusionMatrix.tp}
                                </span>
                                <span className="text-[8px] text-slate-600">Correct Churn</span>
                              </div>
                            </div>
                          </div>
                        ) : (
                          <p className="text-xs text-slate-500 font-mono text-center py-8">
                            Complete training to map confusion matrices.
                          </p>
                        )}
                      </div>
                    </div>

                    <div className="border-t border-slate-950 pt-3 mt-4 text-[10px] text-slate-500 leading-normal">
                      Note: Cell balances update live as SGD epochs converge or tree estimators are sequentialized iteratively.
                    </div>
                  </div>

                  {/* FEATURE IMPORTANCE WEIGHT PLOTS */}
                  <div className="bg-slate-900 border border-slate-900 rounded-xl p-5 shadow-lg lg:col-span-2">
                    <div className="flex flex-col sm:flex-row sm:items-center justify-between border-b border-slate-950 pb-3 mb-4 gap-3">
                      <div>
                        <h3 className="text-xs font-semibold tracking-wider font-mono text-slate-300 uppercase">
                          Empirical Feature Importance Weights
                        </h3>
                        <p className="text-[9px] font-mono text-slate-500 mt-0.5">
                          Normalized model coefficients & CART split frequency
                        </p>
                      </div>
                      
                      <div className="flex items-center gap-2">
                        <span className="text-[10px] font-mono text-slate-400 uppercase tracking-wider">Model:</span>
                        <select
                          value={importanceModel}
                          onChange={e => setImportanceModel(e.target.value as any)}
                          className="bg-slate-950 text-[11px] text-slate-300 border border-slate-800 px-3 py-1.5 rounded-lg outline-none focus:border-indigo-500 font-mono cursor-pointer"
                        >
                          <option value="logisticRegression">Logistic Regression</option>
                          <option value="svm">SVM (Support Vector Machine)</option>
                          <option value="gradientBoosting">Gradient Boosting</option>
                        </select>
                      </div>
                    </div>

                    <div className="h-[210px]">
                      {models[importanceModel] ? (
                        <ResponsiveContainer width="100%" height="100%">
                          {(() => {
                            const activeCoefficients = [...(models[importanceModel]?.coefficients || [])]
                              .sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight))
                              .slice(0, 6);
                            return (
                              <BarChart
                                data={activeCoefficients}
                                margin={{ top: 5, right: 10, left: 10, bottom: 5 }}
                              >
                                <CartesianGrid strokeDasharray="3 3" stroke="#161e2e" />
                                <XAxis dataKey="name" stroke="#64748b" fontSize={9} tickLine={false} />
                                <YAxis stroke="#64748b" fontSize={9} tickLine={false} />
                                <RechartsTooltip
                                  contentStyle={{
                                    backgroundColor: "#141416",
                                    borderColor: "#1F1F22",
                                    rounded: "6px"
                                  }}
                                  itemStyle={{ color: "#fff", fontSize: 10 }}
                                />
                                <Bar dataKey="weight" fill="#6366f1" radius={[3, 3, 0, 0]}>
                                  {activeCoefficients.map((entry, index) => (
                                    <Cell
                                      key={`cell-${index}`}
                                      fill={entry.weight >= 0 ? "#818cf8" : "#ec4899"}
                                    />
                                  ))}
                                </Bar>
                              </BarChart>
                            );
                          })()}
                        </ResponsiveContainer>
                      ) : (
                        <p className="text-xs text-slate-500 font-mono text-center py-16">
                          Perform fitting to inspect key indicators.
                        </p>
                      )}
                    </div>
                  </div>
                </div>

                {/* WHAT-IF ANALYSIS DYNAMIC SIMULATOR (SLIDERS) */}
                <div className="bg-slate-900 border border-slate-900 rounded-xl p-6 shadow-xl space-y-6">
                  <div className="border-b border-slate-950/60 pb-3 mb-4">
                    <h3 className="text-xs font-semibold tracking-wider font-mono text-indigo-400 uppercase">
                      🔬 Interactive "What-If" Predictive Simulator
                    </h3>
                    <p className="text-xs text-slate-400 mt-1">
                      Manipulate behavioral attributes of a custom synthetic subscriber on-the-fly and observe the real-time calculated churn risks predicted across all 3 trained models instantly.
                    </p>
                  </div>

                  <div className="grid grid-cols-1 lg:grid-cols-3 gap-6 items-start">
                    {/* SLIDERS INPUT BLOCK */}
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 lg:col-span-2">
                      <div className="bg-slate-950 p-3.5 rounded-lg border border-slate-900">
                        <span className="text-[10px] tracking-wider font-bold font-mono text-slate-400 uppercase">
                          Engagement Metrics
                        </span>
                        <div className="space-y-4 mt-3">
                          <div>
                            <div className="flex justify-between text-xs text-slate-300 font-mono">
                              <span>Watch Volume ({simWatchTime} Hrs)</span>
                            </div>
                            <input
                              type="range"
                              min="1"
                              max="150"
                              value={simWatchTime}
                              onChange={e => setSimWatchTime(Number(e.target.value))}
                              className="w-full h-1 bg-slate-900 rounded appearance-none cursor-pointer accent-indigo-505"
                            />
                          </div>

                          <div>
                            <div className="flex justify-between text-xs text-slate-300 font-mono">
                              <span>Days Since Active ({simLastActive} Days)</span>
                            </div>
                            <input
                              type="range"
                              min="1"
                              max="30"
                              value={simLastActive}
                              onChange={e => setSimLastActive(Number(e.target.value))}
                              className="w-full h-1 bg-slate-900 rounded appearance-none cursor-pointer accent-indigo-505"
                            />
                          </div>
                        </div>
                      </div>

                      <div className="bg-slate-950 p-3.5 rounded-lg border border-slate-900">
                        <span className="text-[10px] tracking-wider font-bold font-mono text-slate-400 uppercase">
                          Transactions & Friction
                        </span>
                        <div className="space-y-4 mt-3">
                          <div>
                            <div className="flex justify-between text-xs text-slate-300 font-mono">
                              <span>Monthly cost (${simCost})</span>
                            </div>
                            <input
                              type="range"
                              min="9"
                              max="20"
                              value={simCost}
                              onChange={e => setSimCost(Number(e.target.value))}
                              className="w-full h-1 bg-slate-900 rounded appearance-none cursor-pointer accent-indigo-505"
                            />
                          </div>

                          <div>
                            <div className="flex justify-between text-xs text-slate-300 font-mono">
                              <span>Support Tickets ({simTickets})</span>
                            </div>
                            <input
                              type="range"
                              min="0"
                              max="10"
                              value={simTickets}
                              onChange={e => setSimTickets(Number(e.target.value))}
                              className="w-full h-1 bg-slate-900 rounded appearance-none cursor-pointer accent-indigo-505"
                            />
                          </div>
                        </div>
                      </div>

                      <div className="bg-slate-950 p-3.5 rounded-lg border border-slate-900">
                        <span className="text-[10px] tracking-wider font-bold font-mono text-slate-400 uppercase">
                          Demographics & Context
                        </span>
                        <div className="space-y-4 mt-3">
                          <div>
                            <div className="flex justify-between text-xs text-slate-300 font-mono">
                              <span>Subscriber Age ({simAge} Yrs)</span>
                            </div>
                            <input
                              type="range"
                              min="18"
                              max="65"
                              value={simAge}
                              onChange={e => setSimAge(Number(e.target.value))}
                              className="w-full h-1 bg-slate-900 rounded appearance-none cursor-pointer accent-indigo-505"
                            />
                          </div>
                        </div>
                      </div>

                      {/* Dropdowns parameters */}
                      <div className="bg-slate-950 p-3.5 rounded-lg border border-slate-900 space-y-3">
                        <span className="text-[10px] tracking-wider font-bold font-mono text-slate-400 uppercase block">
                          Category Constants
                        </span>
                        <div className="grid grid-cols-2 gap-2">
                          <div className="space-y-1">
                            <label className="text-[9px] font-mono text-slate-500 uppercase">Device</label>
                            <select
                              value={simDevice}
                              onChange={e => setSimDevice(e.target.value)}
                              className="w-full bg-slate-900 text-slate-300 text-xs border border-slate-800 rounded p-1"
                            >
                              <option value="Mobile">Mobile</option>
                              <option value="Smart TV">Smart TV</option>
                              <option value="Tablet">Tablet</option>
                              <option value="Laptop">Laptop</option>
                            </select>
                          </div>

                          <div className="space-y-1">
                            <label className="text-[9px] font-mono text-slate-500 uppercase">Category</label>
                            <select
                              value={simGenre}
                              onChange={e => setSimGenre(e.target.value)}
                              className="w-full bg-slate-900 text-slate-300 text-xs border border-slate-800 rounded p-1"
                            >
                              <option value="Sci-Fi">Sci-Fi</option>
                              <option value="Comedy">Comedy</option>
                              <option value="Drama">Drama</option>
                              <option value="Action">Action</option>
                              <option value="Horror">Horror</option>
                            </select>
                          </div>
                        </div>
                      </div>
                    </div>

                    {/* GAUGES LIVE MODEL PREDICTION NEEDLES */}
                    <div className="bg-slate-950 border border-slate-900 rounded-xl p-5 shadow shadow-black/80 space-y-4">
                      <span className="text-[10px] font-bold font-mono text-indigo-405 tracking-wider uppercase block border-b border-slate-900 pb-2">
                        Simulated Prediction Readout
                      </span>

                      <div className="space-y-4">
                        {/* LR read */}
                        <div>
                          <div className="flex justify-between items-center text-xs font-mono">
                            <span className="text-slate-400">Logistic Regression Probability:</span>
                            <span className="text-white font-bold">{(whatIfPredictions.lr * 105).toFixed(0)}%</span>
                          </div>
                          <div className="w-full bg-slate-900 rounded-full h-2 mt-1 border border-slate-900/60 overflow-hidden">
                            <div
                              className="bg-indigo-500 h-2 rounded-full transition-all duration-300"
                              style={{ width: `${Math.min(100, whatIfPredictions.lr * 100)}%` }}
                            />
                          </div>
                        </div>

                        {/* SVM read */}
                        <div>
                          <div className="flex justify-between items-center text-xs font-mono">
                            <span className="text-slate-400">Linear SVM Classification Risk:</span>
                            <span className="text-white font-bold">{(whatIfPredictions.svm * 105).toFixed(0)}%</span>
                          </div>
                          <div className="w-full bg-slate-900 rounded-full h-2 mt-1 border border-slate-900/60 overflow-hidden">
                            <div
                              className="bg-pink-500 h-2 rounded-full transition-all duration-300"
                              style={{ width: `${Math.min(100, whatIfPredictions.svm * 100)}%` }}
                            />
                          </div>
                        </div>

                        {/* Boosting read */}
                        <div>
                          {(() => {
                            const gbValue = whatIfPredictions.gb * 100;
                            const ciMin = Math.max(0, gbValue - 5);
                            const ciMax = Math.min(100, gbValue + 5);
                            return (
                              <>
                                <div className="flex justify-between items-center text-xs font-mono">
                                  <span className="text-indigo-400 font-semibold">Gradient Boosting (GBDT) Risk:</span>
                                  <div className="flex items-center gap-2">
                                    <span className="text-[10px] text-slate-500 font-mono">Uncertainty: ±5%</span>
                                    <span
                                      className={`font-extrabold text-sm ${
                                        whatIfPredictions.gb >= 0.7
                                          ? "text-red-500"
                                          : whatIfPredictions.gb >= 0.4
                                          ? "text-amber-550"
                                          : "text-emerald-400"
                                      }`}
                                    >
                                      {gbValue.toFixed(0)}%
                                    </span>
                                  </div>
                                </div>

                                <div className="w-full bg-slate-900 rounded-full h-2.5 mt-1 border border-slate-900/60 overflow-hidden">
                                  <div
                                    className={`h-2.5 rounded-full transition-all duration-300 ${
                                      whatIfPredictions.gb >= 0.7
                                        ? "bg-red-500 shadow-md shadow-red-500/20"
                                        : whatIfPredictions.gb >= 0.4
                                        ? "bg-amber-500"
                                        : "bg-emerald-500"
                                    }`}
                                    style={{ width: `${gbValue}%` }}
                                  />
                                </div>

                                {/* Confidence Interval / Error Bars Visualization Container */}
                                <div className="mt-3.5 bg-slate-900/30 border border-slate-900/80 rounded-xl p-3.5 space-y-2 shadow-inner">
                                  <div className="flex justify-between items-center text-[10px] font-mono text-slate-450">
                                    <span className="flex items-center gap-1.5 font-medium">
                                      <span className="w-2 h-2 bg-gradient-to-r from-indigo-500 to-indigo-600 rounded-sm opacity-80" />
                                      95% Confidence Interval Range
                                    </span>
                                    <span className="text-indigo-400 font-bold bg-indigo-950/20 border border-indigo-550/20 px-1.5 py-0.5 rounded">
                                      [{ciMin.toFixed(0)}% — {ciMax.toFixed(0)}%]
                                    </span>
                                  </div>

                                  <div className="relative h-6 flex items-center select-none">
                                    {/* Horizontal alignment track */}
                                    <div className="absolute inset-x-0 h-1 bg-slate-950 rounded-full border border-slate-900/80" />

                                    {/* Colored Confidence interval belt */}
                                    <div
                                      className="absolute h-3 bg-gradient-to-r from-indigo-500/5 to-indigo-500/15 border-l-2 border-r-2 border-indigo-500/80 transition-all duration-300"
                                      style={{
                                        left: `${ciMin}%`,
                                        width: `${ciMax - ciMin}%`
                                      }}
                                    >
                                      {/* Left edge error bar cap (bracket) */}
                                      <div className="absolute left-0 top-0 bottom-0 w-2 flex flex-col justify-between -ml-[1px]">
                                        <div className="w-1.5 h-[1.5px] bg-indigo-400" />
                                        <div className="w-1.5 h-[1.5px] bg-indigo-400" />
                                      </div>
                                      
                                      {/* Right edge error bar cap (bracket) */}
                                      <div className="absolute right-0 top-0 bottom-0 w-2 flex flex-col justify-between -mr-[1px] items-end">
                                        <div className="w-1.5 h-[1.5px] bg-indigo-400" />
                                        <div className="w-1.5 h-[1.5px] bg-indigo-400" />
                                      </div>
                                    </div>

                                    {/* Predicted target indicator point (a visual diamond marker) */}
                                    <div
                                      className="absolute h-5 w-5 -ml-2.5 flex items-center justify-center transition-all duration-300 pointer-events-none"
                                      style={{ left: `${gbValue}%` }}
                                    >
                                      <div
                                        className={`w-3 h-3 rotate-45 border border-white/80 shadow-md shadow-black/80 transition-colors duration-300 ${
                                          whatIfPredictions.gb >= 0.7
                                            ? "bg-red-500"
                                            : whatIfPredictions.gb >= 0.4
                                            ? "bg-amber-500"
                                            : "bg-emerald-500"
                                        }`}
                                      />
                                    </div>
                                  </div>

                                  <div className="flex justify-between text-[8px] font-mono text-slate-500 px-0.5 pt-0.5">
                                    <span>0% (MIN CHURN)</span>
                                    <span>50% (MED)</span>
                                    <span>100% (MAX CHURN)</span>
                                  </div>
                                </div>

                                <span className="text-[9px] font-mono text-slate-500 mt-2 block">
                                  Status Indicator:{" "}
                                  <span
                                    className={
                                      whatIfPredictions.gb >= 0.7
                                        ? "text-red-400 font-bold"
                                        : whatIfPredictions.gb >= 0.4
                                        ? "text-amber-400 font-medium"
                                        : "text-emerald-400 font-medium"
                                    }
                                  >
                                    {whatIfPredictions.gb >= 0.7
                                      ? "EXTREME DANGER (HIGH UNREGISTRATION PROBABILITY)"
                                      : whatIfPredictions.gb >= 0.4
                                      ? "MILD FRICTION WARNING"
                                      : "HEALTHY RECURRENCE CHANCE"}
                                  </span>
                                </span>
                              </>
                            );
                          })()}
                        </div>
                      </div>
                    </div>
                  </div>
                </div>
              </motion.div>
            )}
          </AnimatePresence>
        )}
      </main>

      {/* FOOTER */}
      <footer className="border-t border-slate-900 py-6 px-6 bg-slate-950 mt-auto text-center text-xs text-slate-500">
        <div className="max-w-7xl mx-auto flex flex-col sm:flex-row justify-between items-center gap-4">
          <p className="font-mono">
            Platform: OTT Churn Analytics Studio v2.4 (React 19, Tailwind v4, Recharts)
          </p>
          <div className="flex gap-4 font-mono text-[11px]">
            <span className="cursor-help hover:text-slate-350 flex items-center gap-1">
              <HelpCircle className="h-3 w-3" />
              Developer Panel
            </span>
            <span>Local Time Reference: 2026-05-22 UTC</span>
          </div>
        </div>
      </footer>
    </div>
  );
}

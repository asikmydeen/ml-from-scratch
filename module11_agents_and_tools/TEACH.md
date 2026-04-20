# Module 11: Agents and Tools -- Teaching Guide & Podcast Script

> **Your audience**: Anyone who understands prompting and wants to know how AI goes from answering questions to taking actions.
> **Your goal**: By the end, they should understand the agent loop, function calling, tool design, the ReAct pattern, multi-agent systems, and how to build a production-quality agent.
> **Time**: ~60 minutes if teaching live, or 6 podcast episodes of ~10 minutes each.

---

## The Coffee Shop Pitch (2 minutes)

*Use this when someone asks "What's an AI agent?"*

> You know how ChatGPT answers your questions and then waits for the next one? That's a chatbot. It's reactive -- you talk, it responds.
>
> An agent is different. You give it a GOAL, and it figures out how to achieve it. "Find the cheapest flight to London next Thursday" -- the agent doesn't just say "here's what I'd search for." It actually searches a flight API, compares prices, checks layover options, and comes back with the answer. It took multiple steps, used tools, and made decisions along the way, all without you telling it each step.
>
> The core idea is a loop: observe the current situation, think about what to do next, take an action, observe the result, and repeat until the goal is achieved. That's it. Every agent -- from simple scripts to the most sophisticated AI systems -- runs this same loop.
>
> The model is the brain. The tools are the hands. Search engines, calculators, databases, code execution, file systems -- each tool extends what the agent can do in the world. The model decides WHICH tool to use and WHAT to do with the result. The loop keeps going until the job is done.
>
> The catch? Agents amplify both capabilities AND failure modes. An agent that can write and execute code can also write and execute BAD code. That's why agent design isn't just about making them powerful -- it's about making them reliable. Planning, error recovery, and guardrails are as important as the tools themselves.

---

## Episode 1: What Are AI Agents? (Step 01)

### The Story

Imagine you hire a personal assistant. On day one, you can interact with them in two ways:

Option A: You ask a question, they answer, you ask another question, they answer. You drive every step. That's a chatbot.

Option B: You say "organize my home office." They look at the room, make a plan (sort papers, set up the desk, organize cables, label folders), start executing the plan step by step, adjust when they encounter something unexpected ("these files don't have labels, I'll create some"), and come back when the office is organized. That's an agent.

The fundamental difference is autonomy. A chatbot is like a reference librarian -- ask a question, get an answer. An agent is like a contractor -- describe the outcome you want, and they figure out the steps.

### The Key Ideas to Teach

**Idea 1: The Agent Loop -- Observe, Think, Act, Repeat**

> Every agent in existence runs the same loop:
>
> **Observe**: What is the current state? What tools are available? What have I learned from previous steps?
>
> **Think**: Given the goal and what I know, what should I do next? This is where the language model's reasoning comes in.
>
> **Act**: Execute a tool -- search the web, run code, read a file, call an API.
>
> **Check**: Am I done? Did the action give me what I needed? If yes, produce the final answer. If no, go back to Observe with the new information.
>
> Think of it like a doctor. Observe: patient says their knee hurts. Think: could be a strain, could be a tear -- I need more information. Act: order an X-ray. Observe: X-ray shows no fracture. Think: probably a strain, but let me check range of motion. Act: physical exam. Observe: limited range of motion with swelling. Think: I have enough information. Answer: grade 2 sprain, here's the treatment plan.
>
> The model is the doctor's brain. The tools are the diagnostic equipment. The loop is the diagnostic process.

**Idea 2: Agents vs Chatbots -- A Clean Distinction**

> A chatbot is reactive: you ask, it answers. Single turn. No tools. No memory beyond the conversation. No planning.
>
> An agent is proactive: you set a goal, it pursues it. Multi-step. Uses external tools. Maintains working state. Plans and adjusts.
>
> The same language model can be either one. The difference is the scaffolding around it. Wrap a model in a loop that can call tools and make decisions, and you have an agent. Give it a text-in, text-out interface, and you have a chatbot.
>
> Here's why agents are harder: a chatbot's worst case is a bad answer. An agent's worst case is a bad ACTION. A chatbot that hallucinates a wrong fact is misleading. An agent that hallucinates a wrong API call might delete your data or send emails to the wrong people. The stakes are higher, which is why we need guardrails.

**Idea 3: Types of Agents**

> Not all agents are created equal:
>
> **Conversational agent**: Helps through dialogue, uses a few tools like knowledge base search. Example: customer support bot. Runs 2-5 steps per interaction.
>
> **Task agent**: Completes a specific, bounded task. Example: "find the largest file in this directory and summarize it." Runs 5-20 steps.
>
> **Autonomous agent**: Pursues open-ended goals. Example: "research competitors and write a report." Runs 20-100+ steps and makes many independent decisions.
>
> The more autonomous the agent, the more important guardrails become. A conversational agent that goes slightly off-track just gives a mediocre answer. An autonomous agent that goes off-track can waste hours of compute or take harmful actions.

**Idea 4: Why Now?**

> The concept of AI agents isn't new -- researchers described them decades ago. What's new is that language models are finally good enough to be the "brain."
>
> Before large language models, an agent's reasoning was hard-coded: if condition X, then action Y. Now, the model can reason flexibly: "The file isn't where I expected. Let me search for it. The search returned too many results. Let me narrow by date. Found it."
>
> This flexible reasoning is what makes modern agents feel like a qualitative leap. The agent loop itself is the same -- observe, think, act. But the "think" step went from rigid rules to genuine language understanding and reasoning.

### If Someone Asks...

**"What's the difference between an agent and a script?"**
> A script follows a fixed sequence of steps. An agent makes decisions about what step to take next based on the results of the previous step. If step 3 fails, a script crashes. An agent re-plans and tries a different approach. The key difference is adaptive decision-making.

**"Are agents safe to use?"**
> It depends on the tools you give them and the guardrails you set. An agent with read-only tools (search, read files) is as safe as a chatbot. An agent with write tools (execute code, send emails, modify files) needs careful guardrails: confirmation prompts for dangerous actions, rate limits, and clear boundaries on what it can and cannot do.

**"Is Claude Code an agent?"**
> Yes. You give it a goal ("fix this bug," "add this feature"), it reads files, reasons about the codebase, writes code, runs tests, and iterates until the goal is achieved. It's the agent loop in action: observe the code, think about what change to make, act by editing files, check by running tests.

### Teaching Tip
Run the simple agent live and narrate each loop iteration. "Now it's OBSERVING -- it sees the directory listing. Now it's THINKING -- it decides to check file sizes. Now it's ACTING -- it calls the get_file_size tool. Now it's CHECKING -- is this the biggest? Not sure yet, keep going." Walking through the loop makes the abstract concept concrete.

---

## Episode 2: Function Calling -- Giving the Model a Menu (Step 02)

### The Story

In Episode 1, our agent communicated with tools through free text: the model wrote "I'll search for 'population of France'" and we had to parse that text with regular expressions to figure out what function to call and with what arguments. This is fragile. What if the model writes "Let me look up France's population" instead? The regex breaks.

Function calling fixes this. Instead of parsing free text, you give the model a menu of available functions with exact specifications -- names, descriptions, parameters, types. The model outputs a structured request: `{"function": "search", "arguments": {"query": "population of France"}}`. No ambiguity, no parsing gymnastics.

This is the upgrade from "telling a waiter what you want in a rambling paragraph" to "pointing at items on a menu." The menu constrains the options to valid choices.

### The Key Ideas to Teach

**Idea 1: The Function Calling Flow**

> The flow has six steps, and they always happen in this order:
>
> 1. **Define**: You describe your functions as JSON schemas -- name, description, parameters with types.
> 2. **Ask**: The user asks a question.
> 3. **Decide**: The model reads the question AND the function schemas, and decides: should I call a function, and if so, which one with what arguments?
> 4. **Execute**: Your code runs the function with the model's arguments.
> 5. **Return**: You feed the function's result back to the model.
> 6. **Synthesize**: The model generates a natural language response incorporating the function result.
>
> Think of it like a restaurant. The menu (schemas) defines what's available. The customer (user) says what they want. The waiter (model) translates that into a specific order. The kitchen (your code) prepares it. The waiter brings it back and presents it nicely.
>
> The critical step is #3: the model DECIDING. It has to figure out whether a function is needed (not every question requires one), which function to use, and what arguments to pass. Good function descriptions are what make this decision accurate.

**Idea 2: JSON Schema -- The Function Spec**

> Every function needs a spec so the model knows when to use it and how. The spec includes:
>
> **Name**: A clear identifier. "get_weather" not "func1."
>
> **Description**: When to use this function. This is the most important field because it's what the model reads to decide whether to call it. "Get current weather conditions for a specific city" is better than "weather function."
>
> **Parameters**: What arguments the function accepts, their types, whether they're required, and what values are allowed. "city: string (required), units: 'celsius' or 'fahrenheit' (optional, default: celsius)"
>
> A bad description leads to wrong tool selection. A bad parameter spec leads to wrong arguments. Both waste steps and degrade the user experience.
>
> Think of function schemas like API documentation. The better the docs, the fewer support tickets. The better the schemas, the fewer wrong tool calls.

**Idea 3: When NOT to Call Functions**

> Not every question needs a tool. "What is multiplication?" is a knowledge question -- the model knows this. "What is 347 * 28?" is a computation question -- use the calculator tool. "What's the weather in London?" needs real-time data -- call the weather API.
>
> The model has to make this judgment call, and good function descriptions help. If your calculator description says "Evaluate mathematical expressions to get precise numerical answers," the model knows to use it for "347 * 28" but not for "explain multiplication."
>
> Common mistake: making function descriptions too broad. "Process data" could mean anything. "Calculate the sum, average, min, and max of a list of numbers" is clear and specific.

**Idea 4: Parallel Function Calling**

> Some questions need multiple function calls. "Compare the weather in London and Tokyo" requires two weather lookups. Modern function-calling systems support parallel calls -- the model outputs both calls at once, they execute simultaneously, and results feed back together.
>
> This is faster (parallel execution) and produces better answers (the model sees both results at once and can compare them directly). Without parallel calling, the model would need two separate round-trips.

### If Someone Asks...

**"What's the difference between function calling and tool use?"**
> Function calling is the mechanism -- how the model communicates structured requests. Tool use (Episode 3) is the broader concept of what capabilities those functions provide. Function calling is the language agents speak; tool use is what they say with it.

**"Do all models support function calling?"**
> No. It's a specific capability that requires training. OpenAI, Anthropic, Google, and some open-source models support it natively. For models that don't, you can simulate it with careful prompting: "When you want to call a function, output FUNCTION_CALL: {name, arguments}." Less reliable than native support, but it works.

**"What if the model calls a function with wrong arguments?"**
> Your code should validate arguments before execution and return a clear error message: "Error: 'city' parameter is required but was not provided." The model sees this error and self-corrects on the next try. Always validate; never trust.

### Teaching Tip
Show the function schema for a weather tool, then ask three different questions: "What's the weather in Paris?" (should call the function), "What causes weather?" (should NOT call the function), "What's the weather in Paris in Fahrenheit?" (should call with units parameter). Have students predict which calls the model will make before running it.

---

## Episode 3: Tool Use -- Building the Agent's Hands (Step 03)

### The Story

Function calling gave the agent a way to communicate structured requests. Now we need to build the actual tools -- the capabilities that let the agent interact with the real world. A calculator, a file reader, a web scraper, a code executor, a database querier. Each tool is like giving the agent a new sense or a new appendage.

But here's the design challenge that separates toy agents from production agents: a tool that can "run any Python code" is incredibly powerful. It's also incredibly dangerous. It could delete files, make network requests, or enter infinite loops. Good tool design finds the balance between maximum capability and appropriate safety.

### The Key Ideas to Teach

**Idea 1: Tool Categories**

> Tools fall into natural categories based on what they let the agent do:
>
> **Computation**: Calculator (safe math), code executor (sandboxed Python), data analyzer. These give the agent the ability to crunch numbers and process data.
>
> **Information**: Web search, web scraper, API caller. These give the agent access to external information it doesn't have in its training data.
>
> **File System**: File reader, file writer, directory explorer. These let the agent interact with local data.
>
> **Data**: Database querier, vector search, cache. These let the agent work with structured data stores.
>
> Think of each category as a different type of office equipment. Computation is the calculator and spreadsheet. Information is the phone and internet. File System is the filing cabinet. Data is the database terminal. An agent with all four can do most office work.

**Idea 2: The Six Principles of Tool Design**

> Every well-designed tool follows these principles:
>
> **Clear description**: The model must know WHEN to use this tool. "Calculate mathematical expressions like 2+2, sqrt(16), or pi*r^2" beats "math tool."
>
> **Typed parameters**: Prevent wrong argument types. If the radius should be a number, say so. Don't accept "about three feet."
>
> **Error handling**: When things go wrong (and they will), return a helpful error message, not a crash. "File not found: data.csv. Available files: report.csv, summary.csv" is much better than a stack trace.
>
> **Bounded output**: Don't overwhelm the model's context. If a file is 100,000 lines, don't return all of it. Truncate to 5,000 characters with a note: "Output truncated. 95,000 characters remaining."
>
> **Sandboxing**: Dangerous tools (code execution, system commands) should run in isolated environments. A subprocess, a container, a separate directory -- some boundary that prevents the tool from affecting the broader system.
>
> **Idempotent when possible**: Tools that are safe to retry are safer to use. A "read file" tool can be called ten times with no side effects. A "send email" tool cannot. Know the difference and communicate it.

**Idea 3: Safety Levels**

> Not all tools carry the same risk. A three-tier system works well:
>
> **Level 1 -- Read-only**: Calculator, file reader, web search. These cannot modify anything. Auto-execute without confirmation.
>
> **Level 2 -- Limited write**: File writer (to a specific directory), API calls (to approved endpoints). The user confirms the scope once, then the agent operates within it.
>
> **Level 3 -- Unrestricted**: Code execution, database writes, system commands. These could have irreversible effects. Every single execution requires human confirmation.
>
> Think of it like permissions on a phone. Some apps (clock, calculator) need no permissions. Some need location or camera access once. Some need "full system access" and you think very carefully before granting it.

**Idea 4: MCP -- The USB Standard for Tools**

> Right now, tools are built for specific frameworks. A tool built for LangChain doesn't work in AutoGen. MCP (Model Context Protocol) aims to fix this by creating a universal standard for tool discovery and execution.
>
> Before USB, every device needed its own cable and port. Printers, mice, keyboards -- each had a different connector. USB created one standard, and suddenly any peripheral worked with any computer.
>
> MCP does this for AI tools. A tool server exposes its capabilities through a standard protocol. Any agent client can discover those tools, understand their schemas, call them, and handle results. Build once, use with any agent framework.
>
> This is still early -- MCP is gaining adoption but isn't universal yet. But the direction is clear: tools are becoming interoperable.

### If Someone Asks...

**"What's the most useful tool to give an agent?"**
> Code execution. With a Python executor, the agent can calculate anything, process data, generate charts, parse files, and more. It's like giving someone a Swiss Army knife. The tradeoff is safety -- code execution is the highest-risk tool, so sandboxing is essential.

**"How many tools should an agent have?"**
> Fewer than you think. Models get confused when choosing among 20+ tools. 5-8 well-described tools cover most use cases. If you need more, organize them hierarchically: a "data analysis" meta-tool that internally uses pandas, matplotlib, and statistics tools.

**"What happens when a tool is slow?"**
> The agent waits. For slow tools (web scraping, large file processing), consider timeouts and progress indicators. Some frameworks support asynchronous tool execution where the agent can continue with other steps while waiting. If a tool consistently takes over 30 seconds, consider breaking it into smaller, faster operations.

### Teaching Tip
Build a tool live from scratch: define the name, description, parameters, safety level, and implementation. Then give the agent a task that requires that tool. Students see the full lifecycle: design -> implement -> register -> use. Then deliberately give the tool a bad description and watch the model fail to use it correctly. That drives home why tool design matters.

---

## Episode 4: The ReAct Pattern -- Thinking AND Doing (Step 04)

### The Story

We've seen two approaches so far:

**Chain-of-thought** (from Module 10): The model reasons step by step. Great for thinking, but it's reasoning in a vacuum -- it can't check its facts or get real data.

**Tool use** (Episodes 2-3): The model calls tools. Great for acting, but without reasoning it makes poor decisions about which tool to call and why.

ReAct combines both: the model REASONS about what it should do next, then ACTS by calling a tool, then OBSERVES the result, and reasons again based on what it learned. Thought, Action, Observation, Thought, Action, Observation -- interleaved until the goal is reached.

This is the pattern behind most production agents, and it's elegant because the reasoning step helps the agent plan better actions, and the action results give the reasoning step real-world grounding.

### The Key Ideas to Teach

**Idea 1: The Interleaving Is the Insight**

> Without reasoning, the agent might search for "Eiffel Tower population" when asked "What is the population of the country where the Eiffel Tower is located?" The query is wrong because the agent didn't think about what it actually needs to search for.
>
> Without action, the model might reason: "The Eiffel Tower is in France. France's population is... about 67 million?" It's guessing because it can't check.
>
> With ReAct: "Thought: I need to find which country has the Eiffel Tower, then look up that country's population. I know it's France, but let me verify. Action: search('population of France 2024'). Observation: 68.2 million. Thought: I have a verified answer."
>
> The reasoning guides the action (search for France's population, not the Eiffel Tower's population). The action grounds the reasoning (68.2 million from a source, not a guess).
>
> Think of it like an investigator working a case. They don't just gather evidence randomly (pure acting). They don't just sit in their office theorizing (pure reasoning). They form a hypothesis, gather evidence to test it, update their hypothesis, gather more evidence. ReAct is that investigative process.

**Idea 2: The Format Is the Implementation**

> ReAct is implemented through a specific text format:
>
> Thought: [what I know and what I should do next]
> Action: [tool_name(arguments)]
> Observation: [the tool's actual result -- injected by the system]
>
> The model generates text until it outputs "Action:" -- then the system stops generation, parses the tool call, executes it, appends the real result as "Observation:", and lets the model continue generating the next "Thought."
>
> This is surprisingly simple to implement. Stop sequences (tell the model to stop generating when it outputs certain text) plus string parsing (extract the tool name and arguments from the "Action:" line) is all you need. The model does the hard part -- reasoning and deciding which tool to use.

**Idea 3: Why Reasoning Traces Help Debugging**

> A non-ReAct agent produces: "Question -> Answer." If the answer is wrong, you have no idea why.
>
> A ReAct agent produces: "Question -> Thought 1 -> Action 1 -> Observation 1 -> Thought 2 -> Action 2 -> Observation 2 -> Answer." If the answer is wrong, you can trace EXACTLY where it went wrong. Did it search for the wrong thing? Did it misinterpret the search result? Did it make a reasoning error in combining two facts?
>
> This is like the difference between a student who writes "42" on an exam and a student who shows all their work. The second student's mistakes are diagnosable and fixable. The first student's mistakes are opaque.

**Idea 4: ReAct Failure Modes**

> ReAct isn't perfect. Common failures:
>
> **Repetitive actions**: The agent searches for the same thing twice because it forgot it already tried. Fix: track action history and inject "You already tried this -- try a different approach."
>
> **Premature answering**: The agent gives an answer after just one observation, without enough evidence. Fix: require a minimum number of observations or a confidence check.
>
> **Over-reasoning**: The agent writes ten paragraphs of reasoning before taking its first action. Fix: limit consecutive thoughts to two before requiring an action.
>
> **Observation ignoring**: The agent's reasoning contradicts the tool result -- it got data saying "68 million" but its answer says "65 million" because it's relying on its prior belief instead of the evidence. Fix: explicitly require the agent to reference observations in its reasoning.

### If Someone Asks...

**"Is ReAct the same as Chain-of-Thought?"**
> No. Chain-of-Thought is reasoning without actions -- the model thinks step by step but never checks its reasoning against reality. ReAct interleaves reasoning WITH actions, grounding each thinking step in real data. CoT is thinking on paper. ReAct is thinking AND doing experiments.

**"How many Thought-Action-Observation cycles does a typical task take?"**
> For simple factual questions: 1-3 cycles. For multi-hop reasoning (where the answer to one question is needed to ask the next): 3-5 cycles. For complex research tasks: 5-15 cycles. Set a maximum (often 10-15) to prevent infinite loops.

**"Does the model always know when to stop?"**
> Usually but not always. The model generates "Final Answer:" when it believes it has enough information. Sometimes it stops too early (premature answering) or too late (over-investigating). You can improve this by including examples of when to stop and by adding a "confidence" self-assessment in each Thought step.

### Teaching Tip
Run a ReAct agent on a multi-hop question and display every step in real time. "What is the GDP per capita of the country that hosted the 2024 Olympics?" The agent needs to find the host country (France), find the GDP, find the population, and calculate per capita. Watching the agent navigate these steps -- especially when one search doesn't give the exact data and it has to try again -- makes the pattern come alive.

---

## Episode 5: Multi-Agent Systems -- Teamwork for AI (Step 05)

### The Story

One agent is powerful. But some tasks are too complex for one agent to handle well. Just like a software team has a project manager, developers, and testers, a multi-agent system has a planner, workers, and reviewers. Each agent specializes in one thing and does it well.

Why? Because a single agent trying to plan, code, review, and test simultaneously tends to do all of them mediocrely. But a planner that only plans produces better plans. A coder that only codes produces better code. A reviewer that only reviews catches more bugs. Specialization works for AI just like it works for humans.

### The Key Ideas to Teach

**Idea 1: Communication Patterns -- How Agents Talk**

> Agents need a way to talk to each other. The three main patterns:
>
> **Hub-and-spoke**: One coordinator dispatches tasks to specialized workers. All communication flows through the coordinator, who assigns work, collects results, and manages the overall progress. This is the most common pattern because it's predictable and easy to debug. Think of a project manager with a team.
>
> **Peer-to-peer**: Agents talk directly to each other without a central coordinator. More flexible but can become chaotic -- agents might give each other conflicting instructions or get stuck in loops. Think of a group chat with no leader.
>
> **Hierarchical**: A manager delegates to sub-managers, who delegate to workers. Scales to large tasks but adds communication overhead. Think of a corporate org chart.
>
> For most tasks, hub-and-spoke is the right choice. It's simple, debuggable, and prevents the chaos that comes from uncoordinated agents.

**Idea 2: Agent Roles -- The AI Team**

> A typical multi-agent system has 3-5 roles:
>
> **Planner**: Receives the high-level goal and decomposes it into ordered subtasks. Each subtask has a description, required tools, expected output, and dependencies on other subtasks. The planner is the architect -- it doesn't build anything but designs the blueprint.
>
> **Worker**: Receives a subtask and executes it. Uses tools, generates output, reports results. Different workers can specialize: one for code, one for writing, one for data analysis.
>
> **Reviewer**: Checks completed work for quality. Flags issues, provides feedback. If the reviewer rejects work, it goes back to the worker for revision.
>
> **Researcher**: Gathers context and background information before the worker starts. Reduces the chance of the worker going in the wrong direction.
>
> **Synthesizer**: Takes all completed subtask results and combines them into the final deliverable.
>
> Think of it like a film production. The planner is the director. Workers are the actors and crew. The reviewer is the editor. The researcher is the script consultant. The synthesizer is the post-production team.

**Idea 3: Shared State -- The Message Board**

> Agents need a shared place to communicate. The simplest approach: a message queue that all agents read from and write to.
>
> The planner writes task assignments. Workers read their assignments, execute, and write results. The reviewer reads results and writes feedback. The coordinator manages ordering and handles dependencies.
>
> This shared state is also how you debug multi-agent systems. By reading the message history, you can trace exactly what each agent did, what information it had, and where things went wrong.
>
> Think of it like a project management board (Trello, Jira). Tasks move through columns: To Do, In Progress, Review, Done. Each agent moves tasks between columns as they do their work.

**Idea 4: When to Use Multi-Agent vs Single Agent**

> Multi-agent isn't always better. The added complexity has costs: more messages, more compute, more potential for coordination failures.
>
> **Use a single agent when**: the task is focused, doesn't need quality review, needs low latency, or has a limited compute budget.
>
> **Use multi-agent when**: the task has distinct subtasks requiring different skills, quality review is important, parallel execution would save time, the task benefits from multiple perspectives, or complex planning + execution + verification is needed.
>
> The rule of thumb: if you can describe the task in one sentence and it needs one type of thinking, single agent. If you need to decompose it into parts that require different kinds of expertise, multi-agent.
>
> It's like deciding whether to hire a freelancer or a team. For a logo design: freelancer. For building a house: team.

### If Someone Asks...

**"What happens when agents disagree?"**
> Three resolution strategies: majority vote (three reviewers, two approve -- approved), authority hierarchy (reviewer outranks worker -- reviewer's feedback takes priority), or debate (two agents argue their cases, a judge agent decides based on the strength of arguments). The choice depends on the task: voting for subjective quality, hierarchy for clear chain of command, debate for complex design decisions.

**"How many agents is too many?"**
> More agents means more communication overhead and more chances for miscoordination. For most tasks, 3-5 agents is the sweet spot: a planner, 1-2 workers, a reviewer. Going beyond 5-7 agents usually means you need a hierarchical structure with sub-teams, which adds significant complexity.

**"Are real multi-agent systems just multiple API calls?"**
> At the implementation level, yes. Each "agent" is typically a separate call to the same or different language model, with a different system prompt defining its role. The magic is in the orchestration: what information each agent receives, in what order they operate, and how their outputs are combined. The framework (AutoGen, CrewAI, LangGraph) handles this orchestration.

### Teaching Tip
Run the 3-agent system (planner, worker, reviewer) on a concrete task. Show the planner's task decomposition, then the worker executing each subtask, then the reviewer providing feedback and the worker revising. When the reviewer rejects something and the worker successfully revises it, students see the value of separation of concerns. The revision cycle is the key insight -- it's quality control that a single agent wouldn't have.

---

## Episode 6: Building a Complete Agent (Step 06)

### The Story

You've learned every piece: the agent loop (Episode 1), function calling (Episode 2), tool design (Episode 3), ReAct reasoning (Episode 4), and multi-agent coordination (Episode 5). Now we put them ALL together into a production-quality agent.

A real-world agent isn't just a model with tools. It's a system with five components, and the quality of the whole system is limited by the weakest component. A brilliant planner with no error recovery crashes at the first unexpected result. Powerful tools with no guardrails can take harmful actions. Perfect reasoning with no memory repeats the same mistakes.

### The Key Ideas to Teach

**Idea 1: The Agent Stack -- Five Essential Components**

> Every production agent needs all five:
>
> **Planning**: The agent breaks goals into ordered steps before executing. Without planning, agents thrash -- jumping between random actions without a strategy. It's like a contractor who starts building before reading the blueprints.
>
> **Tools**: The agent's capabilities -- search, calculate, read, write, execute code. Without tools, the agent is just a chatbot. The tool set defines what the agent CAN do.
>
> **Memory**: Short-term (what happened in this session: tool results, reasoning traces) and long-term (what happened in past sessions: learned facts, error patterns). Without memory, the agent repeats mistakes and forgets context.
>
> **Error Recovery**: Tools fail. APIs time out. Files don't exist. The agent needs retry logic (try again for transient errors), fallback tools (use plan B when plan A fails), plan revision (change the approach when a step is impossible), and escalation (ask the human when everything else fails). Without error recovery, the first failure is fatal.
>
> **Guardrails**: Input validation (reject harmful requests), action confirmation (confirm dangerous operations with the user), rate limiting (prevent runaway loops), output checking (verify responses before showing to users). Without guardrails, the agent is powerful but unpredictable.
>
> Think of it like a self-driving car. The planner is navigation (where to go). Tools are the engine and steering (how to move). Memory is the map and trip history. Error recovery is the collision avoidance system. Guardrails are the speed limits and lane markings. Remove any one and the car is dangerous.

**Idea 2: Planning Prevents Thrashing**

> Without a plan, an agent tackles a complex task by trying whatever comes to mind first. It might start writing code before understanding the requirements. Or search for information, then forget what it was looking for and search for something else.
>
> A good planning step produces an ordered list:
>
> Step 1: Read the CSV file to understand its structure. (Tools: file_read. Output: list of columns and data types.)
> Step 2: Calculate key statistics. (Tools: calculate. Output: mean, median, max for each column.)
> Step 3: Identify trends. (Tools: code_execute. Output: trend descriptions.)
> Step 4: Write summary report. (Tools: file_write. Output: report.md.)
>
> Each step has a description, required tools, expected output, and dependencies. The agent executes them in order, checking progress against the plan after each step. If step 2 fails (say the CSV has non-numeric columns), the agent revises the plan rather than blindly retrying.
>
> It's like a recipe. You CAN cook without one, but you'll forget ingredients, skip steps, and end up with a mess. Following a recipe -- and adjusting when something doesn't go as expected -- produces consistent results.

**Idea 3: Error Recovery -- The Production Differentiator**

> Toy agents work in demos where everything goes right. Production agents work when things go wrong. The difference is error recovery strategy:
>
> **Retry**: For transient failures (network timeout, API rate limit). Try again, usually with exponential backoff.
>
> **Retry with modification**: Same error twice? Change the approach. Different search query, different file path, different API parameters.
>
> **Fallback tool**: Primary tool fails entirely? Use an alternative. Calculator crashes? Use the code executor for math. Web search returns nothing? Try a different search engine.
>
> **Plan revision**: A step in the plan is impossible? Revise the plan. If you can't read the CSV (file not found), search for it in other directories, or ask the user for the correct path.
>
> **Context gathering**: Not enough information to proceed? Search for more context before trying again.
>
> **Escalation**: Everything else failed? Ask the human. "I tried to read data.csv but it doesn't exist in any directory I checked. Can you provide the correct file path?"
>
> These are ordered by autonomy: retry is fully automatic, escalation requires human input. The agent should work through them in order, escalating only when automated approaches are exhausted.

**Idea 4: Guardrails -- Safety Is Non-Negotiable**

> An agent without guardrails is a liability. Three levels of guardrails:
>
> **Input guardrails**: Before the agent starts, validate the request. Is it within scope? Does the user have permission? Is the request harmful? A code review agent should refuse "write malware" tasks.
>
> **Action guardrails**: Before each tool execution, check safety. Is this a destructive action? Has the agent entered a loop (calling the same tool 5 times)? Is it trying to access something outside its scope? Dangerous actions (delete files, send emails, execute code) should require user confirmation.
>
> **Output guardrails**: Before returning the result, validate it. Does it contain sensitive data (PII, secrets)? Does it match the expected format? Are factual claims supported by the tool results?
>
> Think of it like safety systems in a factory. You have safety training before work starts (input guardrails), emergency stop buttons on every machine (action guardrails), and quality inspection before shipping (output guardrails). Each catches different types of problems.

**Idea 5: Putting It All Together**

> The flow of a complete agent:
>
> 1. Receive goal from user
> 2. Input guardrails: validate the request
> 3. Planning: decompose into ordered steps
> 4. For each step:
>    a. Select and call the appropriate tool
>    b. Action guardrails: confirm if dangerous
>    c. Execute tool with error handling
>    d. If error: retry -> retry with modification -> fallback -> plan revision -> escalation
>    e. Store result in memory
>    f. Check: is the plan still on track?
> 5. Synthesize final answer from all step results
> 6. Output guardrails: validate the response
> 7. Return to user
>
> Each component is simple. The power is in how they compose. Planning gives structure. Tools give capability. Memory gives continuity. Error recovery gives resilience. Guardrails give safety. Together, they create an agent that can handle real-world tasks reliably.

### If Someone Asks...

**"What's the hardest part of building a production agent?"**
> Error recovery and edge cases. The happy path -- everything works as expected -- takes 20% of the effort. The remaining 80% is handling: tools that return unexpected formats, APIs that rate-limit you, ambiguous user requests, plans that need to change mid-execution, and actions that have side effects you need to track. Production is messy. Building for the mess is the hard part.

**"How do I evaluate if my agent is good?"**
> Five metrics: task completion rate (does it finish the job? target: >80%), steps to completion (how efficient? target: <10 tool calls), error recovery rate (does it handle failures? target: >90% without human help), plan accuracy (how often do steps execute without revision? target: >70%), and hallucination rate (does it make unsupported claims? target: <5%). Track all five across a diverse test set.

**"Should I use an existing agent framework or build from scratch?"**
> For learning: build from scratch (like we've been doing). You understand every component and can debug anything. For production: use a framework (LangGraph, CrewAI). They handle the boring parts -- message routing, state management, serialization -- so you can focus on your specific use case. But ALWAYS understand the fundamentals first. Using a framework you don't understand is cargo-culting.

### Teaching Tip
Build the complete agent incrementally. Start with just the tool loop (bare minimum agent). Add planning -- show how behavior improves. Add error recovery -- break a tool deliberately and show the agent recovering. Add guardrails -- try a harmful request and show it being rejected. Each addition visibly improves the agent. Students see that it's not one monolithic system but composable components.

---

## The Dinner Party Version (30 seconds)

*When someone at dinner asks "What are AI agents?" and you have 30 seconds:*

> Regular AI answers your questions. AI agents accomplish your goals. You say "book me a cheap flight to London" and the agent searches flight sites, compares prices, checks your calendar for conflicts, and presents options. It's an AI that can DO things, not just TALK about them. The core is a loop: think about what to do next, do it, observe the result, think again. The model is the brain, the tools (search, code, APIs) are the hands. The challenge is making them reliable -- handling errors, staying on task, and not doing anything dangerous. It's the difference between a reference librarian and a personal assistant.

---

## The Job Interview Version (2 minutes)

*When an interviewer asks "How would you design an AI agent system?":*

> An agent is an LLM embedded in an observe-think-act loop with access to external tools. The architecture has five core components:
>
> **Planning**: The orchestrator decomposes a user goal into ordered subtasks with dependencies, required tools, and expected outputs. This prevents thrashing and enables progress tracking.
>
> **Tool system**: Functions defined via JSON Schema with typed parameters. The model selects tools through structured function calling. Tools are categorized by safety level: read-only (auto-execute), limited-write (confirm once), unrestricted (confirm each time). Tool design follows principles of clear descriptions, bounded output, error messages not stack traces, and sandboxed execution.
>
> **The ReAct pattern**: The agent alternates between reasoning (Thought -- what to do next) and acting (Action -- tool execution), with tool results injected as Observations. This interleaving gives the model scratch space for planning while grounding reasoning in real data. Stop sequences control the generation-execution boundary.
>
> **Error recovery**: Layered strategy of retry with backoff, retry with modification, fallback tools, plan revision, context gathering, and human escalation -- in that priority order. Combined with memory to avoid repeating the same failures.
>
> **Guardrails**: Input validation on task scope, action confirmation for destructive operations, rate limiting on tool calls, and output validation before returning results.
>
> For complex tasks, I'd use a multi-agent architecture -- hub-and-spoke with a planner, specialized workers, and a reviewer -- communicating through a shared message queue. This applies separation of concerns: each agent does one thing well rather than one agent doing everything mediocrely.
>
> Evaluation metrics: task completion rate >80%, error recovery rate >90%, average steps-to-completion under 10, hallucination rate under 5%. Always test on a diverse set of tasks including failure scenarios.

---

## Common Misconceptions to Address

| What people think | What's actually true |
|---|---|
| "Agents are just chatbots with extra steps" | Agents have autonomy -- they decide what to do next, use tools, and pursue goals across multiple steps. Fundamentally different interaction model. |
| "More tools = better agent" | Too many tools confuse tool selection. 5-8 well-designed tools beat 20 poorly described ones. |
| "Agents can do anything" | Agents can only do what their tools allow. No email tool = can't send email. No code tool = can't compute. |
| "The AI does all the work" | The human designs the tool set, writes the system prompt, sets guardrails, and handles escalation. The AI executes within those boundaries. |
| "ReAct is just Chain-of-Thought with tools" | Close but different. CoT has reasoning with no real-world feedback. ReAct interleaves reasoning with tool-grounded observations, creating a feedback loop. |
| "Multi-agent is always better" | Multi-agent adds communication overhead and coordination complexity. Use it when specialization helps. Single agent is fine for focused tasks. |
| "Agent errors are like chatbot errors" | A chatbot error is a wrong answer. An agent error can be a wrong ACTION -- deleting files, sending emails, making API calls. The stakes are higher. |

---

## Module 11 Recap -- What to Remember

After this module, you should be able to explain:

1. **The agent loop** is observe-think-act-repeat -- the universal pattern for autonomous AI systems, turning chatbots into goal-directed agents
2. **Function calling** gives models a structured way to request tool execution via JSON schemas, replacing fragile text parsing
3. **Tool design** follows six principles (clear description, typed parameters, error handling, bounded output, sandboxing, idempotency) with three safety levels
4. **ReAct** interleaves reasoning and action, so the model's thinking guides its tool use and tool results ground its reasoning
5. **Multi-agent systems** apply separation of concerns -- specialized agents (planner, worker, reviewer) communicating through shared state outperform one generalist agent on complex tasks
6. **Production agents** require all five components (planning, tools, memory, error recovery, guardrails) -- the system is only as good as its weakest component

Each episode builds on the previous. The agent loop is the foundation. Function calling enables reliable tool use. Tool design makes capabilities safe and useful. ReAct makes decisions grounded in reality. Multi-agent makes complex tasks manageable. And the complete agent stack makes everything production-ready.

---

## Transitions to Next Modules

> "You now understand how AI goes from answering questions to taking actions in the world -- planning, using tools, reasoning with ReAct, coordinating multiple agents, and building production-quality systems. You've gone from knowing nothing about ML to understanding gradients, neural networks, transformers, embeddings, search, prompting, and agents. The next frontier is making these systems even more capable: fine-tuning models on your own data, reinforcement learning from human feedback, and deploying all of this at scale. The foundations you've built across these modules will make every advanced topic you encounter from here feel like a natural extension of what you already know."

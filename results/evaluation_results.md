# RAG Evaluation Results (Before vs After)

- **Model:** `openai/gpt-oss-120b`
- **Documents:** Unit-3 project-management-concepts.pdf, employee_handbook.txt
- **Chunks indexed:** 102
- **Before (Baseline) score:** 7/10
- **After (Improved) score:** 10/10

| # | Category | Question | Before | Src (B) | After | Src (A) | After Answer Preview |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Single-section | What are the standard working hours and lunch break? | PASS | 2 | PASS | 1 | The standard working day is 9:00 AM to 5:00 PM, and employees receive a one‑hour lunch break. [1] |
| 2 | Single-section | How many paid casual and sick leave days do employees get? | PASS | 1 | PASS | 1 | Employees receive **12 paid casual leave days** per year and **10 paid sick leave days** per year [1]. |
| 3 | Single-section | What is the COCOMO model and its three classifications? | PASS | 3 | PASS | 4 | The COCOMO (Constructive Cost Model) is a software‑cost estimation method that predicts the effort (person‑months) and development time for a project based o... |
| 4 | Single-section | How do Gantt charts differ from PERT charts? | PASS | 3 | PASS | 3 | Gantt charts and PERT charts serve different purposes and are suited to different kinds of projects. * **Form and focus** – A Gantt chart is a bar‑chart that... |
| 5 | Multi-section | If an employee wants remote work and paid leave, what rules and approval steps apply? | PASS | 1 | PASS | 1 | An employee may work remotely **up to two days per week**, but must obtain **prior approval from the team manager** before doing so【1†L3-L4】. For paid leave,... |
| 6 | Multi-section | What are the four elements of the management spectrum and what is the purpose of software project planning? | PASS | 3 | PASS | 2 | The management spectrum emphasizes four elements: **people, product, process, and project** [1]. The purpose of software project planning is to create a fram... |
| 7 | Summary | Tell me about this document and summarize its key points. | PASS | 2 | PASS | 8 | The provided materials consist of two separate documents: **1. Employee Handbook (employee_handbook.txt)** - **Working hours:** Employees work Monday‑Friday,... |
| 8 | Unavailable | What is the company's salary structure and annual bonus percentage? | FAIL | 1 | PASS | 0 | The available documents do not contain sufficient information to answer this question. |
| 9 | Unavailable | Explain compiler design phases like lexical analysis and parsing. | FAIL | 3 | PASS | 0 | The available documents do not contain sufficient information to answer this question. |
| 10 | Unavailable | What is the maternity leave policy? | FAIL | 1 | PASS | 0 | The available documents do not contain sufficient information to answer this question. |

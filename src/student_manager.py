
import streamlit as st


def evaluate_multiple_students(
    uploaded_files,
    evaluate_student
):
    """
    Evaluate multiple students independently.

    uploaded_files:
        List of uploaded PDF files.

    evaluate_student:
        Your existing single-student evaluation function.
    """

    all_results = []

    progress = st.progress(0)
    status = st.empty()

    total_students = len(uploaded_files)

    for index, uploaded_file in enumerate(uploaded_files):

        student_name = uploaded_file.name.rsplit(".", 1)[0]

        status.info(
            f"Evaluating student {index + 1}/{total_students}: "
            f"{student_name}"
        )

        try:
            # Reset file position before processing
            uploaded_file.seek(0)

            # Call existing evaluation function
            result = evaluate_student(uploaded_file)

            if not isinstance(result, dict):
                raise ValueError(
                    "Evaluation function must return a dictionary."
                )

            all_results.append({
                "student_name": student_name,
                "file_name": uploaded_file.name,
                "status": "Success",
                "result": result,
                "error": None
            })

        except Exception as e:

            all_results.append({
                "student_name": student_name,
                "file_name": uploaded_file.name,
                "status": "Failed",
                "result": {},
                "error": str(e)
            })

        progress.progress((index + 1) / total_students)

    status.success("Student evaluation process completed.")

    return all_results


def show_class_dashboard(all_results):

    st.subheader("Class Performance Dashboard")

    successful = [
        item for item in all_results
        if item["status"] == "Success"
    ]

    if not successful:
        st.warning("No students were evaluated successfully.")
        return

    summary = []

    for student in successful:

        result = student["result"]

        total = float(result.get("total_marks", 0))
        maximum = float(result.get("maximum_marks", 0))

        summary.append({
            "Student": student["student_name"],
            "Total Marks": total,
            "Maximum Marks": maximum,
            "Percentage": (
                round(total / maximum * 100, 2)
                if maximum > 0 else 0
            )
        })

    summary.sort(
        key=lambda item: item["Percentage"],
        reverse=True
    )

    for rank, student in enumerate(summary, start=1):
        student["Rank"] = rank

    import pandas as pd

    df = pd.DataFrame(summary)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Students Evaluated", len(summary))

    with col2:
        st.metric(
            "Class Average",
            f"{df['Percentage'].mean():.2f}%"
        )

    with col3:
        st.metric(
            "Highest Percentage",
            f"{df['Percentage'].max():.2f}%"
        )

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    failed = [
        item for item in all_results
        if item["status"] == "Failed"
    ]

    if failed:
        st.warning(f"{len(failed)} student evaluations failed.")

        for item in failed:
            st.error(
                f"{item['student_name']}: {item['error']}"
            )

    csv = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Class Results CSV",
        data=csv,
        file_name="class_results.csv",
        mime="text/csv"
    )

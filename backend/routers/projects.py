"""
RAG Pipeline — Project Endpoints

CRUD operations for project lifecycle management.
"""
from fastapi import APIRouter, HTTPException

import uuid

from backend import database as db
from backend.models import (
    ProjectCreate,
    ProjectUpdate,
    ProjectResponse,
    ProjectListResponse,
)

router = APIRouter(prefix="/api/projects", tags=["projects"])


@router.get("", response_model=ProjectListResponse)
def list_projects():
    """List all projects with document counts."""
    projects = db.list_projects()
    result = []
    for p in projects:
        docs = db.list_documents(p["id"])
        result.append(ProjectResponse(**p, document_count=len(docs)))
    return ProjectListResponse(projects=result)


@router.post("", response_model=ProjectResponse, status_code=201)
def create_project(body: ProjectCreate):
    """Create a new project with a unique ID."""
    project_id = str(uuid.uuid4())
    project = db.create_project(project_id, body.name, body.description)

    # Create project data directory
    from backend.config import PROJECTS_DIR
    project_dir = PROJECTS_DIR / project_id
    project_dir.mkdir(parents=True, exist_ok=True)

    docs = db.list_documents(project_id)
    return ProjectResponse(**project, document_count=len(docs))


@router.get("/{project_id}", response_model=ProjectResponse)
def get_project(project_id: str):
    """Get a single project by ID."""
    project = db.get_project(project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    docs = db.list_documents(project_id)
    return ProjectResponse(**project, document_count=len(docs))


@router.put("/{project_id}", response_model=ProjectResponse)
def update_project(project_id: str, body: ProjectUpdate):
    """Update project name or description."""
    existing = db.get_project(project_id)
    if not existing:
        raise HTTPException(status_code=404, detail="Project not found")

    updated = db.update_project(
        project_id,
        name=body.name,
        description=body.description,
    )
    docs = db.list_documents(project_id)
    return ProjectResponse(**updated, document_count=len(docs))


@router.delete("/{project_id}", status_code=204)
def delete_project(project_id: str):
    """Delete a project and all its data (documents, images, files)."""
    existing = db.get_project(project_id)
    if not existing:
        raise HTTPException(status_code=404, detail="Project not found")

    # Delete filesystem data
    import shutil
    from backend.config import PROJECTS_DIR
    project_dir = PROJECTS_DIR / project_id
    if project_dir.exists():
        shutil.rmtree(project_dir)

    # Delete the project's knowledge graph
    from backend.services.graph_service import delete_project_graph
    delete_project_graph(project_id)

    # Delete from DB (cascades to documents, images, jobs)
    db.delete_project(project_id)

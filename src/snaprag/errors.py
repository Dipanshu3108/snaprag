"""Exceptions raised by snaprag."""


class SnapRAGError(Exception):
    """Base class for all snaprag errors."""


class InvalidArgumentError(SnapRAGError, ValueError):
    """An argument is missing, malformed or conflicts with another."""


class MetadataError(InvalidArgumentError):
    """Metadata or a metadata filter cannot be stored or searched."""


class ParsingError(SnapRAGError):
    """A file could not be turned into chunks."""


class FileIdConflictError(SnapRAGError):
    """A file_id already belongs to a different file."""


class DatabaseNotFoundError(SnapRAGError):
    """No database exists at the given path."""


class CollectionNotFoundError(SnapRAGError):
    """The database has no collection with the given name."""


class CollectionMismatchError(SnapRAGError):
    """A collection was built with a different model or settings."""

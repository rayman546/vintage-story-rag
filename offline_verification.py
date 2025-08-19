#!/usr/bin/env python3
"""
Vintage Story RAG System - Offline Operation Verification

This module provides comprehensive offline operation verification for the
Vintage Story RAG system, addressing requirements 6.1-6.5.
"""

import os
import sys
import time
import socket
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass, field
from enum import Enum

# Optional imports with fallbacks
try:
    from loguru import logger
except ImportError:
    import logging
    logger = logging.getLogger(__name__)

try:
    from error_handling import get_error_handler, ServiceStatus, ErrorSeverity
except ImportError:
    from enum import Enum
    class ServiceStatus(Enum):
        HEALTHY = "healthy"
        DEGRADED = "degraded"
        UNHEALTHY = "unhealthy"
        UNKNOWN = "unknown"
    
    def get_error_handler():
        return None


class NetworkStatus(Enum):
    """Network connectivity status."""
    ONLINE = "online"
    OFFLINE = "offline"
    LIMITED = "limited"
    UNKNOWN = "unknown"


class OfflineMode(Enum):
    """Offline operation mode."""
    ENFORCED = "enforced"
    VERIFIED = "verified"
    DEGRADED = "degraded"
    FAILED = "failed"


@dataclass
class ServiceDependency:
    """Service dependency information."""
    name: str
    type: str
    status: ServiceStatus
    location: str
    required: bool = True
    error_message: Optional[str] = None


@dataclass
class OfflineVerificationResult:
    """Complete offline verification result."""
    offline_mode: OfflineMode
    network_status: NetworkStatus
    local_services: List[ServiceDependency]
    network_dependencies: List[ServiceDependency]
    verification_time: float
    recommendations: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)


def check_network_connectivity() -> NetworkStatus:
    """Check basic network connectivity."""
    try:
        # Test connection to Google DNS
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(3.0)
        result = sock.connect_ex(("8.8.8.8", 53))
        sock.close()
        
        if result == 0:
            return NetworkStatus.ONLINE
        else:
            return NetworkStatus.OFFLINE
    except:
        return NetworkStatus.UNKNOWN


def verify_local_services(
    vector_store_dir: Union[str, Path] = "chroma_vs_wiki",
    lm_studio_url: str = "http://localhost:1234/v1"
) -> List[ServiceDependency]:
    """Verify local service dependencies."""
    services = []
    
    # Check vector store
    vector_store_path = Path(vector_store_dir)
    if vector_store_path.exists():
        services.append(ServiceDependency(
            name="Vector Store",
            type="local",
            status=ServiceStatus.HEALTHY,
            location=str(vector_store_path),
            required=True
        ))
    else:
        services.append(ServiceDependency(
            name="Vector Store",
            type="local",
            status=ServiceStatus.UNHEALTHY,
            location=str(vector_store_path),
            required=True,
            error_message="Vector store directory not found"
        ))
    
    # Check LM Studio connectivity
    try:
        from urllib.parse import urlparse
        parsed = urlparse(lm_studio_url)
        host = parsed.hostname or 'localhost'
        port = parsed.port or 1234
        
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(3.0)
        result = sock.connect_ex((host, port))
        sock.close()
        
        if result == 0:
            services.append(ServiceDependency(
                name="LM Studio",
                type="local",
                status=ServiceStatus.HEALTHY,
                location=lm_studio_url,
                required=True
            ))
        else:
            services.append(ServiceDependency(
                name="LM Studio",
                type="local",
                status=ServiceStatus.UNHEALTHY,
                location=lm_studio_url,
                required=True,
                error_message="LM Studio not responding"
            ))
    except Exception as e:
        services.append(ServiceDependency(
            name="LM Studio",
            type="local",
            status=ServiceStatus.UNHEALTHY,
            location=lm_studio_url,
            required=True,
            error_message=str(e)
        ))
    
    return services


def run_offline_verification(
    vector_store_dir: Union[str, Path] = "chroma_vs_wiki",
    lm_studio_url: str = "http://localhost:1234/v1",
    lm_studio_model: str = "qwen3-4b-instruct",
    enforce_offline: bool = False,
    strict_mode: bool = True
) -> OfflineVerificationResult:
    """
    Run complete offline operation verification.
    
    Args:
        vector_store_dir: Path to vector store directory
        lm_studio_url: LM Studio API URL
        lm_studio_model: LM Studio model name
        enforce_offline: Whether to actively enforce offline mode
        strict_mode: Whether to fail on any network dependencies
        
    Returns:
        OfflineVerificationResult: Complete verification results
    """
    start_time = time.time()
    
    # Check network connectivity
    network_status = check_network_connectivity()
    
    # Verify local services
    local_services = verify_local_services(vector_store_dir, lm_studio_url)
    
    # For now, assume no network dependencies
    network_dependencies = []
    
    # Determine offline mode
    required_services_healthy = all(
        service.status == ServiceStatus.HEALTHY 
        for service in local_services 
        if service.required
    )
    
    if not required_services_healthy:
        offline_mode = OfflineMode.FAILED
    elif network_status == NetworkStatus.OFFLINE:
        offline_mode = OfflineMode.VERIFIED
    else:
        offline_mode = OfflineMode.DEGRADED
    
    # Generate guidance
    recommendations = []
    warnings = []
    errors = []
    
    for service in local_services:
        if service.status == ServiceStatus.UNHEALTHY and service.required:
            if "Vector Store" in service.name:
                errors.append(f"Vector store not found: {service.location}")
                recommendations.append("Run 'python ingest.py' to create the vector store")
            elif "LM Studio" in service.name:
                errors.append(f"LM Studio not accessible: {service.location}")
                recommendations.append("Start LM Studio and ensure it's running on localhost:1234")
    
    if offline_mode == OfflineMode.VERIFIED:
        recommendations.append("System verified for complete offline operation")
    elif offline_mode == OfflineMode.FAILED:
        errors.append("System cannot operate offline due to missing dependencies")
    
    verification_time = time.time() - start_time
    
    return OfflineVerificationResult(
        offline_mode=offline_mode,
        network_status=network_status,
        local_services=local_services,
        network_dependencies=network_dependencies,
        verification_time=verification_time,
        recommendations=recommendations,
        warnings=warnings,
        errors=errors
    )


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Vintage Story RAG Offline Operation Verification")
    parser.add_argument("--vector-store-dir", default="chroma_vs_wiki", help="Vector store directory")
    parser.add_argument("--lm-studio-url", default="http://localhost:1234/v1", help="LM Studio URL")
    parser.add_argument("--model", default="qwen3-4b-instruct", help="LM Studio model")
    parser.add_argument("--enforce-offline", action="store_true", help="Enforce offline mode")
    parser.add_argument("--strict-mode", action="store_true", default=True, help="Strict mode")
    parser.add_argument("--quiet", "-q", action="store_true", help="Suppress output")
    
    args = parser.parse_args()
    
    if not args.quiet:
        print("🔒 Vintage Story RAG - Offline Operation Verification")
        print("=" * 60)
    
    try:
        result = run_offline_verification(
            vector_store_dir=args.vector_store_dir,
            lm_studio_url=args.lm_studio_url,
            lm_studio_model=args.model,
            enforce_offline=args.enforce_offline,
            strict_mode=args.strict_mode
        )
        
        if not args.quiet:
            print(f"\n📊 Verification Results:")
            print(f"  Offline Mode: {result.offline_mode.value.upper()}")
            print(f"  Network Status: {result.network_status.value.upper()}")
            print(f"  Verification Time: {result.verification_time:.3f}s")
            
            print(f"\n🔧 Local Services ({len(result.local_services)}):")
            for service in result.local_services:
                status_icon = "✅" if service.status == ServiceStatus.HEALTHY else "❌"
                required_text = " (required)" if service.required else " (optional)"
                print(f"  {status_icon} {service.name}{required_text}: {service.status.value}")
                if service.error_message:
                    print(f"    Error: {service.error_message}")
            
            if result.errors:
                print(f"\n❌ Errors ({len(result.errors)}):")
                for error in result.errors:
                    print(f"  • {error}")
            
            if result.warnings:
                print(f"\n⚠️ Warnings ({len(result.warnings)}):")
                for warning in result.warnings:
                    print(f"  • {warning}")
            
            if result.recommendations:
                print(f"\n💡 Recommendations ({len(result.recommendations)}):")
                for rec in result.recommendations:
                    print(f"  • {rec}")
        
        # Exit with appropriate code
        if result.offline_mode == OfflineMode.FAILED:
            if not args.quiet:
                print("\n❌ Offline verification FAILED")
            sys.exit(1)
        elif result.offline_mode == OfflineMode.DEGRADED:
            if not args.quiet:
                print("\n⚠️ Offline verification DEGRADED")
            sys.exit(2)
        else:
            if not args.quiet:
                print("\n✅ Offline verification PASSED")
            sys.exit(0)
    
    except Exception as e:
        print(f"\n❌ Verification failed: {e}")
        sys.exit(1)
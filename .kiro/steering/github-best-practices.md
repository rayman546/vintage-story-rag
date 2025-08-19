# GitHub Best Practices

This document outlines comprehensive best practices for using GitHub effectively and securely in software development projects. Following these guidelines will ensure clean collaboration, maintainable code history, and robust security.

## Repository Structure and Organization

### Repository Setup
- **Create meaningful directory structure**: Group related files into logical directories
- **Comprehensive README.md**: Include project purpose, installation instructions, usage examples, and contribution guidelines
- **Essential files**: Include LICENSE, .gitignore, CONTRIBUTING.md, and SECURITY.md
- **Repository limits**: Keep repositories under 10GB, directories under 3,000 entries, and limit to 5,000 branches maximum

### Repository Settings
- **Default branch**: Use `main` as the default branch name
- **Repository visibility**: Set appropriate visibility (public/private) based on project requirements
- **Topics and description**: Add relevant topics and clear description for discoverability
- **Repository features**: Enable Issues, Discussions, and Projects as needed

## Branching Strategy

### Branch Naming Conventions
Use lowercase letters with hyphens to separate words. Follow this structured approach:

**Main Branches:**
- `main`: Production-ready code (stable, deployable)
- `develop`: Integration branch for ongoing development
- `release/v1.0.0`: Preparation for production releases

**Feature Branches:**
- `feature/user-authentication`: New features or enhancements
- `feature/JIRA-1234-add-payment`: Include ticket numbers when applicable

**Maintenance Branches:**
- `bugfix/fix-login-error`: Non-critical bug fixes
- `hotfix/security-patch`: Critical production fixes
- `refactor/optimize-api`: Code restructuring without functional changes
- `chore/update-dependencies`: Maintenance tasks
- `docs/api-usage`: Documentation updates

### Branching Workflow
1. **Create feature branches** from `main` or `develop`
2. **Keep branches focused** on single features or fixes
3. **Regular updates**: Merge `develop` into feature branches regularly
4. **Short-lived branches**: Merge and delete branches promptly after completion
5. **Linear history**: Use rebase when appropriate to maintain clean history

## Commit Message Best Practices

### Commit Message Format
```
type(scope): brief description

Detailed explanation of what and why, not how.
Wrap at 72 characters per line.

Refs: #123
Reviewed-by: John Doe
```

### Commit Types
- `feat`: New features (`feat(auth): add user login`)
- `fix`: Bug fixes (`fix(ui): resolve button overlap`)
- `docs`: Documentation changes (`docs: update README`)
- `refactor`: Code refactoring (`refactor: optimize query performance`)
- `test`: Adding or modifying tests (`test: add unit tests for login`)
- `chore`: Maintenance tasks (`chore: update dependencies`)
- `perf`: Performance improvements (`perf: improve caching strategy`)
- `style`: Code style changes (`style: fix indentation`)

### Commit Guidelines
- **Imperative mood**: Write as commands ("Add feature" not "Added feature")
- **Concise subject**: Keep under 50 characters
- **Detailed body**: Explain what and why, not how
- **Single logical change**: One commit per logical change
- **No periods**: Don't end subject lines with periods

## Pull Request Management

### Pull Request Naming
Use prefixes to indicate the type of change:
```
feat(auth): Add user authentication system
fix(login): Fix login error on mobile devices
refactor(api): Clean up API service code
docs(setup): Update README with setup instructions
hotfix(payment): Fix critical payment processing bug
```

### Pull Request Description Template
```markdown
## Summary
Brief overview of changes and their purpose.

## Related Issues
Closes #123
Related to #456

## Changes Made
- Detailed list of changes
- Key architectural decisions
- Breaking changes (if any)

## Testing
- [ ] Unit tests added/updated
- [ ] Integration tests pass
- [ ] Manual testing completed

## Screenshots/Videos
(If applicable)

## Additional Notes
Any other relevant information or considerations.
```

### Pull Request Best Practices
- **Small, focused PRs**: Keep changes manageable and reviewable
- **Clear descriptions**: Provide context and reasoning
- **Link issues**: Reference related issues and tickets
- **Request reviews**: Assign appropriate reviewers
- **Update branches**: Keep PR branches up to date with target branch
- **Resolve conflicts**: Address merge conflicts promptly

## Branch Protection and Security

### Branch Protection Rules
Configure protection for important branches (`main`, `develop`):

**Required Settings:**
- ✅ Require pull request reviews before merging
- ✅ Require status checks to pass before merging
- ✅ Require branches to be up to date before merging
- ✅ Require signed commits
- ✅ Restrict pushes that create files larger than 100MB
- ✅ Block force pushes
- ✅ Restrict deletions

**Advanced Settings:**
- Require review from code owners
- Dismiss stale reviews when new commits are pushed
- Require review from administrators
- Allow specified actors to bypass required pull requests

### Repository Rulesets
Use GitHub's newer rulesets feature for more granular control:

1. **Create organization-level rulesets** for consistency across repositories
2. **Use "Evaluate" mode** to test rulesets before enforcement
3. **Configure bypass permissions** for automated processes (bots, CI/CD)
4. **Monitor ruleset insights** to understand impact and compliance

### Security Best Practices

#### Access Control
- **Principle of least privilege**: Grant minimum necessary permissions
- **Regular access reviews**: Audit and remove unnecessary access
- **Use teams**: Organize permissions through teams rather than individual access
- **Repository roles**: Use appropriate roles (Read, Triage, Write, Maintain, Admin)

#### Authentication and Authorization
- **Require 2FA**: Enforce two-factor authentication for all users
- **Use SSO**: Implement single sign-on for centralized access control
- **Strong passwords**: Enforce password policies
- **Personal access tokens**: Use fine-grained tokens with minimal scope

#### Secrets Management
- **Never commit secrets**: Use .gitignore to exclude sensitive files
- **Enable secret scanning**: Use GitHub's built-in secret scanning
- **Use GitHub Secrets**: Store sensitive data in repository/organization secrets
- **Rotate secrets**: Regularly update and rotate access tokens and keys
- **Replace exposed secrets**: Assume any committed secret is compromised

#### Dependency Security
- **Enable Dependabot**: Automate dependency updates and security alerts
- **Review dependencies**: Regularly audit third-party dependencies
- **Use dependency scanning**: Enable GitHub's dependency vulnerability scanning
- **Pin versions**: Use specific versions rather than ranges for critical dependencies

## Code Review Process

### Review Guidelines
- **Timely reviews**: Respond to review requests within 24 hours
- **Constructive feedback**: Provide specific, actionable feedback
- **Focus on important issues**: Prioritize logic, security, and maintainability over style
- **Approve when ready**: Don't withhold approval for minor style issues
- **Test the changes**: Pull and test significant changes locally

### Review Checklist
- [ ] Code follows project conventions and style guidelines
- [ ] Changes are well-tested with appropriate test coverage
- [ ] Documentation is updated if needed
- [ ] No sensitive information is exposed
- [ ] Performance implications are considered
- [ ] Security best practices are followed
- [ ] Breaking changes are clearly documented

## Issue and Project Management

### Issue Templates
Create templates for:
- Bug reports with reproduction steps
- Feature requests with use cases
- Security vulnerabilities (private template)
- Documentation improvements

### Issue Labels
Use consistent labeling system:
- **Type**: `bug`, `feature`, `documentation`, `question`
- **Priority**: `critical`, `high`, `medium`, `low`
- **Status**: `needs-triage`, `in-progress`, `blocked`, `ready-for-review`
- **Area**: `frontend`, `backend`, `api`, `database`

### Project Boards
- Use GitHub Projects for tracking work
- Create clear workflows (To Do, In Progress, Review, Done)
- Link issues and pull requests to project items
- Regular project board maintenance and updates

## Continuous Integration and Deployment

### GitHub Actions Best Practices
- **Secure workflows**: Use pinned action versions (`actions/checkout@v4`)
- **Minimal permissions**: Use `permissions` to limit token scope
- **Environment secrets**: Use environment-specific secrets
- **Matrix builds**: Test across multiple environments
- **Caching**: Use action caching to improve performance
- **Status checks**: Configure required status checks for branch protection

### Workflow Security
- **Review third-party actions**: Audit actions before use
- **Use official actions**: Prefer GitHub and verified publisher actions
- **Limit workflow permissions**: Use minimal required permissions
- **Secure runners**: Use GitHub-hosted runners or secure self-hosted runners

## Documentation Standards

### Repository Documentation
- **README.md**: Project overview, setup, and usage instructions
- **CONTRIBUTING.md**: Guidelines for contributors
- **CODE_OF_CONDUCT.md**: Community standards and expectations
- **SECURITY.md**: Security policy and vulnerability reporting
- **CHANGELOG.md**: Version history and changes
- **LICENSE**: Clear licensing information

### Code Documentation
- **Inline comments**: Explain complex logic and business rules
- **API documentation**: Document public interfaces and endpoints
- **Architecture decisions**: Record significant architectural choices
- **Setup guides**: Detailed development environment setup

## Collaboration and Communication

### Team Collaboration
- **Clear communication**: Use descriptive commit messages and PR descriptions
- **Regular updates**: Keep team informed of progress and blockers
- **Knowledge sharing**: Document decisions and share learnings
- **Respectful interactions**: Follow code of conduct and be constructive

### External Collaboration
- **Contribution guidelines**: Clear instructions for external contributors
- **Issue triage**: Respond to external issues promptly
- **Community management**: Foster positive community interactions
- **Recognition**: Acknowledge and credit contributors

## Backup and Recovery

### Repository Backup
- **Regular backups**: Implement automated backup solutions
- **Multiple locations**: Store backups in different locations/services
- **Test restores**: Regularly test backup restoration procedures
- **Include metadata**: Backup issues, PRs, and other repository data

### Disaster Recovery
- **Recovery procedures**: Document step-by-step recovery processes
- **Access management**: Ensure recovery access is properly managed
- **Communication plan**: Define communication during incidents
- **Regular testing**: Test disaster recovery procedures periodically

## Monitoring and Maintenance

### Repository Health
- **Regular audits**: Review repository settings and permissions
- **Dependency updates**: Keep dependencies current and secure
- **Performance monitoring**: Monitor repository size and performance
- **Security scanning**: Regular security scans and vulnerability assessments

### Metrics and Analytics
- **Track key metrics**: Monitor PR merge times, issue resolution, and contributor activity
- **Repository insights**: Use GitHub's built-in analytics
- **Custom dashboards**: Create dashboards for team-specific metrics
- **Regular reviews**: Conduct periodic repository health reviews

## Compliance and Governance

### Organizational Policies
- **Naming conventions**: Enforce consistent repository and branch naming
- **Required files**: Mandate essential files (LICENSE, README, etc.)
- **Security requirements**: Implement organization-wide security policies
- **Compliance checks**: Regular compliance audits and reporting

### Legal and Licensing
- **Clear licensing**: Include appropriate license files
- **Contributor agreements**: Use contributor license agreements when needed
- **Third-party licenses**: Track and comply with dependency licenses
- **Export compliance**: Consider export control regulations for sensitive code

---

## Quick Reference Checklist

### New Repository Setup
- [ ] Create comprehensive README.md
- [ ] Add appropriate LICENSE file
- [ ] Configure .gitignore for project type
- [ ] Set up branch protection rules
- [ ] Enable security features (secret scanning, Dependabot)
- [ ] Create issue and PR templates
- [ ] Configure required status checks

### Daily Development
- [ ] Use descriptive branch names
- [ ] Write clear commit messages
- [ ] Create focused pull requests
- [ ] Request appropriate reviews
- [ ] Respond to review feedback promptly
- [ ] Keep branches up to date
- [ ] Delete merged branches

### Security Maintenance
- [ ] Review and rotate access tokens
- [ ] Monitor security alerts
- [ ] Update dependencies regularly
- [ ] Audit repository permissions
- [ ] Scan for exposed secrets
- [ ] Review third-party integrations

By following these best practices, you'll maintain a secure, well-organized, and collaborative development environment that scales with your team and project needs.